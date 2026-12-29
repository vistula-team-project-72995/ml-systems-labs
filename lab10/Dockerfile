# Optional container packaging for the FastAPI inference prototype
FROM python:3.11-slim
WORKDIR /app
COPY lab10/requirements.txt lab10/requirements.txt
RUN pip install --no-cache-dir -r lab10/requirements.txt
COPY lab10 lab10
ENV ORT_THREADS=1
ENV REQUEST_LOG_PATH=/app/lab10/logs/requests.jsonl
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "lab10.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
