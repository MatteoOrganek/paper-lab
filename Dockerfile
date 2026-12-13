FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    RUNS_DIR=/runs

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY earnings_sim.py trend_poc.py paper_ledger.py scheduler_daemon.py dashboard_app.py \
     data_updater.py strategy_runner.py ml_core.py ./
COPY strategies ./strategies
RUN useradd --uid 10001 --create-home app \
    && mkdir -p /data/exports /data/state /runs \
    && chown -R app:app /app /data /runs

USER 10001:10001
ENV PYTHONUNBUFFERED=1

CMD ["python", "dashboard_app.py", "--host", "0.0.0.0", "--port", "8080", \
     "--runs-dir", "/runs", "--state-db", "/data/paper_state.sqlite", \
     "--prices-file", "/data/prices.csv"]
