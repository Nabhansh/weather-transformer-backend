FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PROJ_NETWORK=OFF
ENV SERVICE_ROOT=/app

WORKDIR /app

COPY requirements.txt .

RUN echo FORCE_SCIPY_REBUILD_2026-09-25 && pip install --no-cache-dir -r requirements.txt && python -c 'import scipy; print("SciPy installed:", scipy.__version__)'

COPY . .

RUN mkdir -p /app/cache

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
