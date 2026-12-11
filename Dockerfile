FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    VLBI_DB_PATH=/app/data/obs_vault.sqlite3 \
    VLBI_HOST=0.0.0.0 \
    VLBI_PORT=18492

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 18492

CMD ["python3", "-m", "vlbi_slot_ranker.cli", "serve", "--host", "0.0.0.0", "--port", "18492"]
