FROM python:3.11-slim

WORKDIR /scripts
ENV PYTHONPATH="/scripts"

# Устанавливаем системную библиотеку OpenMP, необходимую для работы LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Копируем бинарник uv для быстрой и детерминированной установки
COPY --from=ghcr.io/astral-sh/uv:0.5.14 /uv /uvx /bin/

COPY requirements.lock .
RUN uv pip install --system --no-cache --require-hashes --no-deps -r requirements.lock

COPY --chown=10001:10001 . /scripts
USER 10001
