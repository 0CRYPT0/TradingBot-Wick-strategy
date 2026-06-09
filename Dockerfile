FROM python:3.13-slim

WORKDIR /app

# install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy strategy script and historical data
COPY stra-sweep-tp-leverage-live.py .
COPY data_BTCUSDT_4h.csv .

# env vars are injected at runtime via --env-file, never baked in
ENV PYTHONUNBUFFERED=1
ENV PYTHONIOENCODING=utf-8

CMD ["python", "stra-sweep-tp-leverage-live.py"]
