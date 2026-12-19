"""Gunicorn production configuration for Render deployment."""
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
# Default to 1 worker x 4 threads so Render free tier (512 MB RAM) avoids
# duplicate scikit-learn memory overhead and SQLite startup seed collisions.
# Raise WEB_CONCURRENCY when running against PostgreSQL on higher-RAM plans.
workers = int(os.environ.get("WEB_CONCURRENCY", "1"))
threads = int(os.environ.get("GUNICORN_THREADS", "4"))
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))
graceful_timeout = 30
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
preload_app = True
