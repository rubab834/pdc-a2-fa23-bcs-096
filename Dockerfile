
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir flask pillow gunicorn

RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

COPY app/ .

EXPOSE 8000

CMD ["gunicorn", "--workers", "1", "--timeout", "120", "--bind", "0.0.0.0:8000", "app:app"]
