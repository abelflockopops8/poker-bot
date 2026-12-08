# Chipzen Abel v8, pure-Python evaluator, Python 3.12 SDK runtime.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /bot
RUN pip install --no-cache-dir 'chipzen-bot~=0.6' \
    && find /usr/local/lib/python3.12 -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
COPY bot.py /bot/bot.py
COPY v8_strategy.py /bot/v8_strategy.py
COPY eval7.py /bot/eval7.py
RUN groupadd -g 10001 bot && useradd -u 10001 -g bot -m -d /bot bot \
    && chown -R bot:bot /bot \
    && find / -xdev -perm /6000 -type f -exec chmod a-s {} +
USER 10001
ENTRYPOINT ["python", "-u", "/bot/bot.py"]
