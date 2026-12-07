"""FastAPI service. Run: uvicorn app.main:app --reload"""
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db
from .chatbot import Chatbot

STATIC = Path(__file__).parent / "static"
bot: Chatbot | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global bot
    bot = Chatbot()
    yield


app = FastAPI(title="Support Chatbot", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    session_id: str | None = None


class FeedbackIn(BaseModel):
    message_id: int
    helpful: bool


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/chat")
def chat(body: ChatIn):
    sid = body.session_id or uuid.uuid4().hex
    r = bot.reply(body.message, sid)
    return {"session_id": sid, "message_id": r.message_id, "response": r.response,
            "intent": r.intent, "confidence": round(r.confidence, 3), "fallback": r.fallback}


@app.get("/history/{session_id}")
def history(session_id: str):
    return db.history(session_id, bot.db_path)


@app.post("/feedback")
def feedback(body: FeedbackIn):
    db.add_feedback(body.message_id, body.helpful, bot.db_path)
    return {"ok": True}


@app.get("/stats")
def stats():
    return db.stats(bot.db_path)


@app.get("/health")
def health():
    return {"status": "ok", "encoder": bot.encoder.name}
