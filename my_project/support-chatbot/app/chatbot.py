"""Core retrieval-based chatbot with lightweight conversational context."""
import json
from dataclasses import dataclass

import numpy as np

from . import config, db
from .nlp import FOLLOWUP_RE, HANDOFF_RE, PRONOUN_RE, build_encoder

FALLBACK = ("I'm not sure I understood that. Could you rephrase, or type 'agent' "
            "to reach a human at support@example.com?")
HANDOFF = "Connecting you to a human agent. Please email support@example.com or call 1-800-555-0199."


@dataclass
class Reply:
    response: str
    intent: str | None
    confidence: float
    fallback: bool
    message_id: int | None = None


class Chatbot:
    def __init__(self, faq_path=config.FAQ_PATH, db_path=None, encoder=None):
        with open(faq_path, encoding="utf-8") as f:
            self.faqs = json.load(f)
        self.db_path = db_path
        self.encoder = encoder or build_encoder([x["question"] for x in self.faqs])
        self.matrix = self.encoder.encode([x["question"] for x in self.faqs])
        db.init_db(db_path)

    def _match(self, text):
        q = self.encoder.encode([text])[0]
        scores = self.matrix @ q
        i = int(np.argmax(scores))
        return i, float(scores[i])

    def _contextualize(self, message, session_id):
        """Short/ambiguous follow-ups ("how long does it take?") borrow the previous topic."""
        turns = db.recent_turns(session_id, config.CONTEXT_TURNS, self.db_path)
        prev = next((t for t in reversed(turns) if t["intent"] not in (None, "greeting", "thanks")), None)
        short = len(message.split()) <= 6
        if prev and short and (PRONOUN_RE.search(message) or FOLLOWUP_RE.match(message)):
            topic = next((f["question"] for f in self.faqs if f["intent"] == prev["intent"]), "")
            return f"{topic} {message}", prev["intent"]
        return message, None

    def reply(self, message: str, session_id: str) -> Reply:
        message = message.strip()
        if HANDOFF_RE.search(message):
            r = Reply(HANDOFF, "human_handoff", 1.0, False)
        else:
            query, prev_intent = self._contextualize(message, session_id)
            i, score = self._match(query)
            if score < config.CONFIDENCE_THRESHOLD and prev_intent:
                # follow-up didn't improve things: stay on the prior topic's answer
                i, score = self._match(message)
            if score >= config.CONFIDENCE_THRESHOLD:
                faq = self.faqs[i]
                r = Reply(faq["answer"], faq["intent"], score, False)
            else:
                r = Reply(FALLBACK, None, score, True)
        r.message_id = db.log_message(session_id, message, r.response, r.intent,
                                      r.confidence, r.fallback, self.db_path)
        return r
