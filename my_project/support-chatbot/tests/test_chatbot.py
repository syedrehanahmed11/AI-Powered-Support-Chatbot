import os
import tempfile

import pytest

os.environ["CHATBOT_USE_TRANSFORMER"] = "0"  # tests run offline with TF-IDF

from app import db  # noqa: E402
from app.chatbot import Chatbot  # noqa: E402


@pytest.fixture
def bot():
    path = os.path.join(tempfile.mkdtemp(), "t.db")
    return Chatbot(db_path=path)


def test_matches_intent(bot):
    assert bot.reply("how do I reset my password", "s1").intent == "reset_password"
    assert bot.reply("what payment methods can I use", "s2").intent == "payment_methods"


def test_fallback(bot):
    r = bot.reply("quantum chromodynamics lagrangian", "s3")
    assert r.fallback and r.intent is None


def test_handoff(bot):
    assert bot.reply("let me talk to a human", "s4").intent == "human_handoff"


def test_context_followup(bot):
    bot.reply("What is your refund policy?", "s5")
    r = bot.reply("how long does it take?", "s5")
    assert r.intent == "refund_time"


def test_logging_and_feedback(bot):
    r = bot.reply("track my order", "s6")
    db.add_feedback(r.message_id, True, bot.db_path)
    assert len(db.history("s6", bot.db_path)) == 1
    assert db.stats(bot.db_path)["helpful_rate"] == 1.0
