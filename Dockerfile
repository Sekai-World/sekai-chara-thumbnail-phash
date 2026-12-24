FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY sekai_card_id ./sekai_card_id
RUN pip install --no-cache-dir ".[api]"
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "sekai_card_id.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
