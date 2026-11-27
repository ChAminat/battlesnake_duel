FROM python:3.12.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py snake.py gunicorn.conf.py ./
ENV PORT=8000 PYTHONUNBUFFERED=1 MOVE_BUDGET_MS=60 MAX_DEPTH=3
EXPOSE 8000
USER 10001
CMD ["gunicorn", "--config", "gunicorn.conf.py", "server:app"]
