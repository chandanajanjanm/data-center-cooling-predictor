FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/backend/requirements.txt

COPY ml /app/ml
COPY data/processed/ann_sequences.npz /app/data/processed/ann_sequences.npz

CMD ["python", "-m", "ml.inference.test_predict"]