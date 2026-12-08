# Abel v8 for Chipzen. Uses Docker to build a real container image.
# Native eval7 0.1.7 requires Python 3.10 and a C build toolchain.
FROM python:3.10-slim AS wheelbuilder
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'Cython==0.29.37' setuptools wheel
RUN pip wheel --no-build-isolation --wheel-dir /wheels 'eval7==0.1.7'

FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /bot
COPY --from=wheelbuilder /wheels /wheels
RUN pip install --no-cache-dir 'chipzen-bot~=0.6' \
    && pip install --no-cache-dir --no-index --find-links=/wheels 'eval7==0.1.7' \
    && rm -rf /wheels \
    && find /usr/local/lib/python3.10 -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
COPY bot.py /bot/bot.py
COPY v8_strategy.py /bot/v8_strategy.py
RUN groupadd -g 10001 bot && useradd -u 10001 -g bot -m -d /bot bot \
    && chown -R bot:bot /bot \
    && find / -xdev -perm /6000 -type f -exec chmod a-s {} +
USER 10001
ENTRYPOINT ["python", "-u", "/bot/bot.py"]
