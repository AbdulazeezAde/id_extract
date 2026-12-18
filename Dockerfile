FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY models ./models
COPY scripts ./scripts
RUN pip install --no-cache-dir ".[api,paddle]" \
    && python scripts/verify_models.py

EXPOSE 8000
CMD ["uvicorn", "idextract.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
