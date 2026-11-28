FROM python:3.12.14-slim AS native_builder
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY build_native.py native_search.cpp native_search.h ./
RUN python build_native.py

FROM python:3.12.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py snake.py secondary.py duel.py attacks.py escape.py matrix_game.py opponent_model.py gunicorn.conf.py native_search.py build_native.py native_search.cpp native_search.h ./
COPY --from=native_builder /app/_native_search.so /app/native_build.json ./
ENV PORT=8000 PYTHONUNBUFFERED=1 MOVE_BUDGET_MS=80 MAX_DEPTH=10
EXPOSE 8000
USER 10001
CMD ["gunicorn", "--config", "gunicorn.conf.py", "server:app"]
