# Hive server: FastAPI + the audited core. CPU-only PyTorch (the server only validates small updates).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OTEL_SDK_DISABLED=true
WORKDIR /srv
# requirements.lock pins every package with hashes (CPU torch from the PyTorch index); regenerate with the
# command at its top after editing server/requirements.txt or server/requirements.in.
COPY server/requirements.lock server/requirements.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r server/requirements.lock
COPY core core
COPY worker worker
COPY server server
ENV PYTHONPATH=/srv/core:/srv/server
CMD exec uvicorn app.main:app --app-dir server --host 0.0.0.0 --port ${PORT:-8080} --no-access-log --proxy-headers --forwarded-allow-ips='*'
