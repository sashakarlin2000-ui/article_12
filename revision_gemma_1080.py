"""Gemma follow-up. Run offline first. Original results are read only."""
import argparse
import signal
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
import random
import sqlite3
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from retrieval import FEATURES, _prepare_data
from llm_predictor import build_prompt, parse_llm_output

DATA = Path("data/processed/market_data_with_regime.csv")
OLD = Path("results_revision_gemma_1800")
OUT = Path("results_revision_gemma_1080")
MODEL = "google/gemma-4-31b-it"
URL = "https://polza.ai/api/v1/chat/completions"
SEED = 20261222
ARMS = "empty nearest fixed_regime random3 nearest_outcomes random_outcomes k1 k5".split()
SYSTEM = ("You output only JSON. UP means next trading close above current close, "
          "DOWN means otherwise. Historical days may be random or similar. "
          "If present, forward_return is the historical next-close return as a fraction.")


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True)


def rank(history, row):
    scaler = StandardScaler()
    z = scaler.fit_transform(history[FEATURES].astype(float))
    q = scaler.transform(row[FEATURES].to_frame().T.astype(float))
    return history.assign(sim=cosine_similarity(q, z)[0]).sort_values(
        ["sim", "Date"], ascending=False)


def plan():
    if hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != (
            "db6a71368a869ca59d710c3fc3e7456bc80b574fae4655a994ace0967c3bda22"):
        raise SystemExit("CSV differs from the article dataset. Check the file before running.")
    data = _prepare_data(pd.read_csv(DATA), 1)
    groups = []
    for ticker in "AAPL AMZN MSFT NVDA SPX TSLA".split():
        d = data[data.Ticker == ticker].copy()
        d["next_open"] = d.Open.shift(-1)
        d["next_close"] = d.Close.shift(-1)
        window = d[d.Date.between("2026-07-16", "2026-10-08")]
        if len(window) != 60 or window[FEATURES + ["market_regime", "market_regime_label",
                "next_open", "next_close"]].isna().any().any():
            raise ValueError(ticker)
        for _, row in window.iterrows():
            date = str(row.Date.date())
            base = ticker + "/" + date
            h = d[d._target_end_date < row.Date].dropna(subset=FEATURES + ["forward_return"])
            all_days = rank(h, row)
            same = all_days[all_days.market_regime == row.market_regime]
            if len(same) < 3 or len(all_days) < 5:
                raise ValueError("Too few candidates " + base)
            rng = random.Random(str(SEED) + base)
            controls = all_days.iloc[sorted(rng.sample(range(len(all_days)), 3))]
            choices = [all_days[:0], all_days[:3], same[:3], controls, all_days[:3],
                       controls, all_days[:1], all_days[:5]]
            group = []
            for arm, chosen in zip(ARMS, choices):
                days = []
                for _, a in chosen.iterrows():
                    item = dict(date=str(a.Date.date()), similarity=round(float(a.sim), 4),
                                regime=str(a.market_regime))
                    if arm.endswith("_outcomes"):
                        item["forward_return"] = float(a.forward_return)
                    days.append(item)
                payload = dict(date=date, ticker=ticker, market_regime=str(row.market_regime_label),
                               features=dict(return_5d=float(row.return_5d),
                                             volatility_20d=float(row.volatility_20d),
                                             rsi=float(row.RSI),
                                             distance_from_MA200=float(row.distance_from_MA200)),
                               similar_days=days)
                body = dict(model=MODEL, temperature=0, max_tokens=2048,
                            messages=[dict(role="system", content=SYSTEM),
                                      dict(role="user", content=build_prompt(payload))])
                group.append(dict(id=base+"/"+arm, ticker=ticker, date=date, arm=arm,
                                  truth="UP" if row.next_close > row.Close else "DOWN",
                                  intraday="UP" if row.next_close > row.next_open else "DOWN",
                                  body=body))
            rng.shuffle(group)
            groups.append(group)
    random.Random(SEED).shuffle(groups)
    all_jobs = [j for g in groups for j in g]
    original = {j["id"]: j for j in all_jobs if j["arm"] in ARMS[:5]}
    prev = pd.read_csv(OLD/"predictions.csv")
    if len(prev) != 1800 or set(prev.id) != set(original):
        raise SystemExit("Expected 1800 original predictions. No API calls made.")
    for row in prev.itertuples():
        if (row.served_model != MODEL or row.prediction not in ("UP","DOWN","HOLD")
                or any(getattr(row, field) != original[row.id][field]
                       for field in ("date","ticker","truth","intraday","arm"))):
            raise SystemExit("Original results mismatch at " + row.id)
    old_plan = OLD/"plan.jsonl"
    if old_plan.exists():
        saved = [json.loads(line) for line in old_plan.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(saved) != 1800 or {j["id"]:j for j in saved} != original:
            raise SystemExit("Original prompt plan differs; no API calls made.")
        print("Verified 1800 original prompts against local plan.")
    else:
        print("No old plan.jsonl: reconstructed controls from original seed and CSV.")
    # Prioritize the outcome control. Interleave K=1 and K=5 on matching observations.
    new = [j for j in all_jobs if j["arm"] == "random_outcomes"]
    new += [j for j in all_jobs if j["arm"] in ("k1", "k5")]
    return new, prev


def export(db, jobs, prev):
    results = {k: json.loads(v) for k, v in db.execute("SELECT id, result FROM ok")}
    rows = []
    for j in jobs:
        if j["id"] in results:
            r = {k:v for k,v in j.items() if k != "body"}
            r.update(results[j["id"]])
            rows.append(r)
    if not rows:
        return
    fresh = pd.DataFrame(rows)
    fresh.to_csv(OUT/"new_predictions.csv", index=False)
    df = pd.concat([prev, fresh], ignore_index=True)
    df["active"] = df.prediction != "HOLD"
    df["correct"] = df.prediction == df.truth
    df.to_csv(OUT/"predictions.csv", index=False)
    stats = df.groupby("arm").agg(n=("id","size"), accuracy=("correct","mean"),
                                   coverage=("active","mean"), correct=("correct","sum"))
    stats["active_accuracy"] = df[df.active].groupby("arm").correct.mean()
    stats.to_csv(OUT/"summary.csv")
    if len(df) != 2880:
        return
    print(stats)
    print("Different close-close vs open-close directions:", (df.truth != df.intraday).sum()//len(ARMS), "/360")
    # Paired circular moving-block bootstrap over dates, keeping all six tickers together.
    rng = np.random.default_rng(SEED)
    blocks = (rng.integers(60, size=(5000,12,1)) + np.arange(5)) % 60
    comparisons = []
    for i,k in [(2,4),(2,1),(4,1),(3,2),(5,2),(5,6),(6,4),(7,2),(8,2),(8,7)]:
        a,b = [df[df.arm == ARMS[n-1]].set_index(["date","ticker"]).sort_index() for n in (i,k)]
        common = a.active & b.active
        for metric,mask in [("accuracy", a.active | ~a.active), ("coverage", a.active | ~a.active),
                            ("common_active_accuracy", common)]:
            col = "active" if metric == "coverage" else "correct"
            diff = (a[col].astype(int)-b[col].astype(int))*mask
            num = diff.groupby(level=0).sum().to_numpy()
            den = mask.groupby(level=0).sum().to_numpy()
            if not den.sum():
                continue
            n = num[blocks].sum((1,2))
            m = den[blocks].sum((1,2))
            lo,hi = np.quantile(n[m>0]/m[m>0], [.025,.975])
            comparisons.append([ARMS[i-1],ARMS[k-1],metric,den.sum(),num.sum()/den.sum(),lo,hi])
    pd.DataFrame(comparisons,columns="A B metric n A_minus_B low95 high95".split()).to_csv(
        OUT/"paired.csv", index=False)


def wait_seconds(header, attempt):
    delay = min(60*2**attempt, 600)
    if header:
        try:
            delay = max(delay, int(header))
        except ValueError:
            try:
                delay = max(delay, parsedate_to_datetime(header).timestamp()-time.time()+1)
            except (TypeError, ValueError, OverflowError):
                pass
    return delay


def run(db, jobs, args):
    import requests
    load_dotenv(".env")
    key = os.getenv("POLZA_API_KEY")
    if not key:
        raise SystemExit("Missing POLZA_API_KEY in .env")
    done = {r[0] for r in db.execute("SELECT id FROM ok")}
    spent = db.execute("SELECT coalesce(sum(cost),0) FROM attempts").fetchone()[0]
    if not done.issubset({j["id"] for j in jobs}):
        raise SystemExit("Unexpected IDs in follow-up database")
    print(f"Saved {len(done)}/1080, reported cost {spent:.4f} RUB", flush=True)
    queue = deque((j, 0) for j in jobs if j["id"] not in done)
    pending = {}
    next_slot = 0.0
    count = 0
    stop = None

    def interrupt(*_):
        nonlocal stop
        stop = "Interrupted. In-flight requests saved where possible."

    def send(j):
        return requests.post(URL, json=j["body"], timeout=(15,120),
                             headers={"Authorization":"Bearer "+key}, allow_redirects=False)

    def collect(j, attempt, resp):
        nonlocal next_slot, spent
        uid = j["id"]
        status = resp.status_code
        body = resp.json() if status == 200 else {}
        usage = body.get("usage") or {}
        cost = usage.get("cost_rub")
        with db:
            db.execute("INSERT INTO attempts VALUES(?,?,?,?,?)",
                       (uid, datetime.now(timezone.utc).isoformat(), status, cost, encode(body)))
        if status in (429, 500, 502, 503, 504):
            delay = wait_seconds(resp.headers.get("Retry-After"), attempt)
            print(f"{uid} HTTP {status}, pause {delay:.0f}s", flush=True)
            if attempt == 5:
                raise SystemExit("Repeated API errors. Resume later.")
            next_slot = max(next_slot, time.monotonic() + delay)
            queue.appendleft((j, attempt + 1))
            return
        if status != 200:
            raise SystemExit(f"HTTP {status}, stopped at {uid}")
        if cost is None:
            raise SystemExit("Missing cost_rub. Check balance before continuing.")
        spent += float(cost)
        try:
            result = parse_llm_output(body["choices"][0]["message"]["content"])
        except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as err:
            print(f"{uid} invalid output: {type(err).__name__}",flush=True)
            if attempt >= 1:
                raise SystemExit("Repeated invalid output; inspect attempts before resuming.")
            queue.append((j, attempt + 1))
            return
        result.update(cost_rub=cost, provider=body.get("provider"), served_model=body.get("model"))
        with db:
            db.execute("INSERT INTO ok VALUES(?,?)", (uid,encode(result)))
        done.add(uid)
        if len(done) % 25 == 0:
            print(f"Projected total: {spent*1080/len(done):.2f} RUB", flush=True)
        print(f"{len(done)}/1080 {uid} {spent:.4f} RUB",flush=True)

    # Only the main thread touches SQLite, the budget and the shared rate limit.
    print(f"Workers: {args.workers}, total RPM: {args.rpm}", flush=True)
    old_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while queue or pending:
                for future in [f for f in pending if f.done()]:
                    j, attempt = pending.pop(future)
                    try:
                        collect(j, attempt, future.result())
                    except (Exception, SystemExit) as exc:
                        # Keep draining paid requests even on a fatal error.
                        print(f"{j['id']}: {type(exc).__name__}: {exc}", flush=True)
                        stop = "Stopped after error. Check balance before resuming."

                if not stop and (count >= args.limit or spent >= args.budget):
                    stop = "Reached call limit or reported cost threshold."
                # Drain outstanding costs before sending the last few jobs near budget.
                room = args.budget - spent
                can_send = (not stop and queue and len(pending) < args.workers
                            and (not pending or room >= 0.20 * (len(pending) + 1)))
                delay = next_slot - time.monotonic()
                if can_send and delay <= 0:
                    j, attempt = queue.popleft()
                    pending[pool.submit(send, j)] = (j, attempt)
                    next_slot = time.monotonic() + 60 / args.rpm
                    count += 1
                    continue
                timeout = min(0.5, delay) if can_send else 0.5
                if pending:
                    wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                elif can_send:
                    time.sleep(timeout)
                else:
                    break
    finally:
        signal.signal(signal.SIGINT, old_handler)
    if stop:
        print(stop, flush=True)
        if stop.startswith("Stopped after error"):
            raise SystemExit(1)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Send paid requests")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests sharing one RPM limit")
    parser.add_argument("--rpm", type=int, default=10)
    parser.add_argument("--limit", type=int, default=1080, help="HTTP attempts per invocation")
    parser.add_argument("--budget", type=float, default=40, help="Cumulative reported RUB stop threshold")
    args = parser.parse_args()
    if min(args.rpm,args.limit,args.workers) < 1 or not 0 < args.budget < float("inf"):
        parser.error("Use positive limits")
    OUT.mkdir(exist_ok=True)
    jobs, prev = plan()
    if len({j["id"] for j in jobs}) != 1080 or len({j["date"] for j in jobs}) != 60:
        raise ValueError("Unexpected panel")
    manifest = OUT/"plan.jsonl"
    content = "".join(encode(j)+"\n" for j in jobs).encode()
    if manifest.exists() and manifest.read_bytes() != content:
        raise SystemExit("Different plan. Keep existing results separate.")
    if not manifest.exists():
        manifest.write_bytes(content)
    print("1080 forecasts prepared. Paid mode:",args.run,flush=True)
    db = sqlite3.connect(OUT/"run.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS ok(id TEXT PRIMARY KEY, result TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS attempts(id TEXT, utc TEXT, status INTEGER, cost REAL, body TEXT)")
    try:
        if args.run:
            run(db,jobs,args)
    finally:
        export(db,jobs,prev)
        db.close()


if __name__ == "__main__":
    main()
