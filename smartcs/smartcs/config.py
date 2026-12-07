"""Konfigurasi terpusat Smart CS Sentiment Chatbot."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
REPORT_DIR = BASE / "reports"
STATIC_DIR = BASE / "static"

DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "smartcs.db"))
ADMIN_KEY = os.getenv("ADMIN_KEY", "admin123")      # GANTI untuk deployment sungguhan!
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

LABELS = ["negatif", "netral", "positif"]
MAX_MESSAGE_LEN = 1000
