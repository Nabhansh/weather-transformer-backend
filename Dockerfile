FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY models ./models
COPY meteonet_api.py .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn meteonet_api:app --host 0.0.0.0 --port ${PORT:-8000}"]