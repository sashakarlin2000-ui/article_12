"""Offline checks for the revised manuscript. Run from the repository root."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results_revision_gemma_1080")
data = pd.read_csv("data/processed/market_data_with_regime.csv").sort_values(["Ticker","Date"])
future = data.groupby("Ticker")[["Close","Open"]].shift(-1)
data["truth"] = np.where(future.Close > data.Close, "UP","DOWN")
data["intraday"] = np.where(future.Close > future.Open, "UP","DOWN")
panel = data[data.Date.between("2026-07-16","2026-10-08")].set_index(["Date","Ticker"]).sort_index()
assert len(panel) == 360 and panel.index.is_unique and panel.index.get_level_values(0).nunique()==60
print("Different directions:",(panel.truth!=panel.intraday).sum(),panel.truth.value_counts().to_dict())

d = pd.read_csv(ROOT/"predictions.csv").set_index("id")
assert d.index.is_unique and len(d)==2880 and d.served_model.eq("google/gemma-4-31b-it").all()
assert d.active.eq(d.prediction!="HOLD").all() and d.correct.eq(d.prediction==d.truth).all()
def arm(name):
    x = d[d.arm==name].set_index(["date","ticker"]).sort_index()
    assert x.index.equals(panel.index) and (x[["truth","intraday"]].values==panel[["truth","intraday"]].values).all()
    return x
for name,row in pd.read_csv(ROOT/"summary.csv").set_index("arm").iterrows():
    x = arm(name)
    assert np.allclose(row,[len(x),x.correct.mean(),x.active.mean(),x.correct.sum(),x[x.active].correct.mean()])
print(pd.crosstab(d.arm,d.prediction))
ix=(np.random.default_rng(20261222).integers(60,size=(5000,12,1))+np.arange(5))%60
def paired(delta,mask):
    def draw(v):
        return v.groupby(level=0).sum().to_numpy()[ix].sum((1,2))
    n,m=draw(delta*mask),draw(mask)
    return [mask.sum(),delta[mask].mean(),*np.quantile(n[m>0]/m[m>0],[.025,.975])]
pairs=pd.read_csv(ROOT/"paired.csv")
assert len(pairs)==30
for r in pairs.itertuples():
    a,b=arm(r.A),arm(r.B)
    common=a.active & b.active
    mask=common if r.metric=="common_active_accuracy" else a.active|True
    col="active" if r.metric=="coverage" else "correct"
    delta=a[col].astype(int)-b[col].astype(int)
    assert np.allclose([r.n,r.A_minus_B,r.low95,r.high95],paired(delta,mask))
    if r.metric=="accuracy":
        print(r.A,r.B,"common gain, A only correct, B only correct:",
              delta[common].sum(),(a.correct & ~b.active).sum(),(b.correct & ~a.active).sum())
a=arm("nearest_outcomes")
for label in ["UP","DOWN"]:
    print("vs constant",label,paired(a.correct.astype(int)-(a.truth==label).astype(int),a.active|True))

records=[]
with open("article_results/recovered_raw/llm_responses.jsonl",encoding="utf-8") as file:
    for line in file:
        r=json.loads(line)["record"]
        if r["status"]=="ok" and r["model"] in ("ollamacloud:gpt-oss:20b","ollamacloud:gpt-oss:120b"):
            records.append([r["retrieval_mode"],r["date"],r["ticker"],r["model"].split(":")[-1],
                            r["response"]["prediction"],float(r["response"]["confidence"])])
raw=pd.DataFrame(records,columns=["mode","Date","Ticker","model","prediction","confidence"])
assert len(raw)==1440
for mode,g in raw.groupby("mode"):
    print(mode)
    wide=g.pivot(index=["Date","Ticker"],columns="model",values=["prediction","confidence"]).sort_index()
    assert wide.index.equals(panel.index) and wide.notna().all().all()
    p=wide.prediction
    q=wide.confidence.astype(float)
    tie=pd.Series(np.isclose(q["20b"],q["120b"],rtol=1e-9,atol=1e-12),index=p.index)
    same=p["20b"]==p["120b"]
    opposite=(~same)&(p!="HOLD").all(axis=1)
    abstain=(~same)&~opposite
    print("opposite, HOLD vs direction",opposite.sum(),abstain.sum())
    for name in ["20b","120b"]:
        active=p[name]!="HOLD"
        correct=p[name]==panel.truth
        wins=(q[name]==q.max(axis=1))&~tie&opposite
        print(name,"wins, correct",wins.sum(),correct[wins].sum(),"active n, mean confidence, accuracy",
              active.sum(),q[name][active].mean(),correct[active].mean())
    cw=p["20b"].where(q["20b"]>q["120b"],p["120b"]).mask(tie&~same,"HOLD")
    extra=(~same)&(cw!="HOLD")
    print("ties",tie[opposite].sum(),"resolved HOLD, correct",(extra&abstain).sum(),(cw==panel.truth)[extra&abstain].sum())
    print("extra, correct",extra.sum(),(cw==panel.truth)[extra].sum())
    for first,other in [("20b","120b"),("120b","20b")]:
        basic=p[first].where(p[first]!="HOLD",p[other])
        delta=(cw==panel.truth).astype(int)-(basic==panel.truth).astype(int)
        print("priority",first,(basic==panel.truth)[extra].sum(),paired(delta,extra))
