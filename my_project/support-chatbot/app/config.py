import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = os.getenv("CHATBOT_DB", str(BASE_DIR / "chatbot.db"))
FAQ_PATH = os.getenv("CHATBOT_FAQS", str(BASE_DIR / "data" / "faqs.json"))
MODEL_NAME = os.getenv("CHATBOT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
USE_TRANSFORMER = os.getenv("CHATBOT_USE_TRANSFORMER", "1") == "1"
CONFIDENCE_THRESHOLD = float(os.getenv("CHATBOT_THRESHOLD", "0.45"))
CONTEXT_TURNS = int(os.getenv("CHATBOT_CONTEXT_TURNS", "3"))
