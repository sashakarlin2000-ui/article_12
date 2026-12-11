# Additional Qwen Experiment — Groq

## Model
- Provider: Groq
- Model: qwen/qwen3.8-27b
- Model alias: groq:qwen/qwen3.8-27b

## Experimental setup
- Evaluation period: 60 days per ticker
- Instruments: AAPL, AMZN, MSFT, NVDA, SPX, TSLA
- Retrieval modes: standard, regime-aware
- Top-K historical analogues: 3
- Workers: 2
- RPM setting: 10

## Execution
The experiment was executed in two parts:

1. AAPL, AMZN, MSFT — 360 successful responses.
2. NVDA, SPX, TSLA — 360 successful responses.

Total: 720 successful responses, 0 API errors.

## Output structure
- llm_responses.jsonl — combined model responses.
- llm_prompts_log.jsonl — combined prompt log.
- predictions_*.csv — combined prediction tables.
- run_metadata.json — combined experiment metadata.
- part1/ and part2/ — complete original run outputs, including
  individual evaluation summaries and equity curve plots.

## Evaluation note
Original summary.csv and evaluation files are preserved separately
in part1 and part2. Aggregate metrics should be recalculated from
the combined predictions.

## Model version note
The provider model identifier is qwen/qwen3.8-27b.
An immutable backend build/version was not recorded.