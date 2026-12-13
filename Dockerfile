
FROM python:3.11-slim

WORKDIR /app

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ .

EXPOSE 8000

CMD ["gunicorn", "--workers", "1", "--timeout", "120", "--bind", "0.0.0.0:8000", "app:app"]
