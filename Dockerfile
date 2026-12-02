FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY frontend frontend
COPY data/tiles data/tiles
ENV PYTHONPATH=/app/backend
CMD exec uvicorn app:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8080}
COPY data/labels data/labels
