"""One process; bounded concurrent requests. PORT is supplied by the host."""
import logging
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = 1
worker_class = "gthread"
threads = 4
control_socket_disable = True  # No runtime-management socket is needed here.
timeout = 30  # Process watchdog, NOT the Battlesnake move time budget.
graceful_timeout = 10
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info").lower()
logging.basicConfig(level=loglevel.upper())
