# Local paper-trading research

This project is local-only. It has no broker, order, credential, or live-trading
integration. `t212_adapter.py` is intentionally not copied into Docker or imported
by the ledger, scheduler, dashboard, or updater.

## Data and timing

Only `data_updater.py` uses the network. It downloads unadjusted closes,
adjusted closes, dividends, and volume from yfinance, validates prices and NYSE
coverage, warns on moves above 25%, and atomically writes `data/prices.csv`.
Strategies use `adj_close`; the paper ledger marks holdings at `close` and
credits ex-date dividends.

Price rows are `date,ticker,close,adj_close,dividend,volume`; dividends are
cash per share on the ex-date and zero on other dates.

```sh
python data_updater.py --mode once --output data/prices.csv
python data_updater.py --mode daemon --output data/prices.csv
```

The compose updater runs daily at 20 minutes after the NYSE close. The
close-based scheduler runs at 60 minutes after close and waits up to three
hours for complete prices. On NYSE trading days, the updater retries stale or
failed downloads every 10 minutes for 2.5 hours; on non-trading days it attempts
one download. It preserves the previous file if current-session data never
arrives. It does not run at 09:35. Docker dashboard
publishing is loopback-only by default.

Outside Docker, path defaults use `./data` and `./runs`. In Docker they derive
from `DATA_DIR=/data` and `RUNS_DIR=/runs`.

## Signals and ledger

`signals.csv` requires `date,info_date,ticker,...`. `info_date` must be earlier
than `date`. A signal using close T is stored as `date=next NYSE session`,
`info_date=T`, and fills at that later close.

```csv
date,info_date,ticker,signal_id,action,target_weight
2026-12-14,2026-12-11,SPY,trend_252,target,0.142857
```

Run a ledger:

```sh
python paper_ledger.py --prices-file data/prices.csv \
  --signals-file data/signals.csv \
  --state-db data/paper_state.sqlite \
  --export-dir data/exports \
  --fee-bps 1 --slippage-bps 4 --cash-ticker BIL
```

Use `--cash-ticker none` for zero cash return. The default BIL close-to-close
return is applied to uninvested cash. Default costs are 1 bp fee plus 4 bp
slippage.

Every enabled strategy has isolated state under
`data/strategies/<id>/`, with `signals.csv`, `paper_state.sqlite`, and `exports/`.
No strategy ledger shares a SQLite file.

Historical validation uses a separate output tree and is never exposed as
paper state:

```sh
python strategy_runner.py --replay --start-date 2010-01-01 \
  --strategy trend_252 --strategy trend_sma200
```

The runner writes `pending_targets.json` with the latest information date and
next-session action and executable weights. A strategy's first signal is always
a target; subsequent non-rebalance sessions hold the last target weights.
Replay's `--start-date` also gates its first signal date.

## Strategies

Generate lagged signals idempotently:

```sh
python strategy_runner.py --prices-file data/prices.csv --strategies-dir data/strategies
python strategy_runner.py --strategy trend_252 --strategy trend_sma200
```

Specs and hashes are defined in `strategies/registry.py`. Parameter changes require
a new spec ID and account. ML logit/GBM use shared frozen trial-3 helpers in
`ml_core.py`, expanding-window purged refits, and six-month refit logging.
They require 100 valid labelled training rows; shorter histories are warned and
produce no position, while other model failures are raised. Model-version hashes
include feature code and estimator parameters. ML hysteresis state resets at
refit boundaries, which is a documented deviation from the research harness.
RSI(2) uses simple rolling means for its two-session gains/losses.
The earnings-event strategy is disabled until an events file exists.

## Scheduler

```sh
python scheduler_daemon.py --mode once --session close \
  --close-offset-minutes 60
python scheduler_daemon.py --mode daemon --session close \
  --close-offset-minutes 60
```

One scheduler job checks data, runs each enabled strategy runner, then fills
that strategy ledger. Per-strategy exceptions are logged and isolated; daemon
mode continues with other strategies. Status health requires a non-failed
status updated within five days.

## Dashboard

```sh
python dashboard_app.py --host 127.0.0.1 --port 8080 \
  --runs-dir runs --state-db data/paper_state.sqlite
```

Routes: `/`, `/compare`, `/s/<id>`, `/about`, `/health`, `/api/strategies`,
`/api/strategy/<id>`, and `/api/compare`. Strategy IDs are allowlisted and
filesystem paths are built only from the registry. SQLite is read-only.
The dashboard has the TESSERA 8px-grid design, local/system fonts, inline SVG
charts, data-table fallbacks, and no external assets.

## Docker

```sh
docker compose up --build -d
docker compose ps
docker compose logs -f
```

Copy `.env.example` to `.env`. Default dashboard bind is
`127.0.0.1:8080`. The container runs as UID 10001.

## Tests

```sh
python -m unittest discover -s tests -v
python trend_poc.py --selftest
python earnings_sim.py --selftest
python paper_ledger.py --help
python scheduler_daemon.py --help
```

## Limitations

This is a local historical/paper simulator, not a broker statement. It does not
model taxes, exchange holidays in fills, exact corporate actions, partial fills,
market impact, or counterparty behavior. Close data and external research sources
can be incomplete or revised. Historical performance is not evidence of future
performance. Cash and fee assumptions may differ from real execution.
