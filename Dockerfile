# Hive server: FastAPI + the audited core. CPU-only PyTorch (the server only validates small updates).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OTEL_SDK_DISABLED=true
WORKDIR /srv
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY server/requirements.txt server/requirements.txt
RUN pip install --no-cache-dir -r server/requirements.txt
COPY core core
COPY worker worker
COPY server server
ENV PYTHONPATH=/srv/core:/srv/server
CMD exec uvicorn app.main:app --app-dir server --host 0.0.0.0 --port ${PORT:-8080} --no-access-log --proxy-headers --forwarded-allow-ips='*'
