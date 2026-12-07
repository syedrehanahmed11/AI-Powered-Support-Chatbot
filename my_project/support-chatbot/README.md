# AI-Powered Support Chatbot

FAQ/customer-support chatbot using NLP, with contextual follow-ups and SQLite interaction logs.

**Stack:** Python · NLTK (preprocessing) · Hugging Face Transformers (sentence embeddings) · FastAPI · SQLite

## How it works
1. `data/faqs.json` holds intents (question + answer). Edit it to fit your business.
2. Each FAQ question is embedded with `sentence-transformers/all-MiniLM-L6-v2` (via `transformers`, mean pooling).
   If the model can't be downloaded, it falls back to NLTK-preprocessed TF-IDF automatically.
3. A user message is embedded and matched by cosine similarity. Below `CHATBOT_THRESHOLD` (0.45) it returns a fallback.
4. **Context:** short follow-ups ("how long does it take?") are merged with the previous topic from the session history.
5. Saying "agent"/"human" triggers a handoff message.
6. Every turn (message, response, intent, confidence, fallback flag) and thumbs-up/down feedback is logged in SQLite.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 for the chat UI, or http://127.0.0.1:8000/docs for the API.

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | `{message, session_id?}` → response, intent, confidence |
| GET | `/history/{session_id}` | Conversation log |
| POST | `/feedback` | `{message_id, helpful}` |
| GET | `/stats` | Totals, fallbacks, top intents, helpful rate |
| GET | `/health` | Status + active encoder |

## Test
```bash
pytest -q
```

## Deploy
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt && python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
Mount a volume for `chatbot.db` (set `CHATBOT_DB`) so logs persist.

## Config (env vars)
`CHATBOT_DB`, `CHATBOT_FAQS`, `CHATBOT_MODEL`, `CHATBOT_USE_TRANSFORMER` (0/1), `CHATBOT_THRESHOLD`, `CHATBOT_CONTEXT_TURNS`

## Ideas to extend
Add a generative fallback (e.g. a small instruction-tuned model), admin dashboard for `/stats`, retraining FAQs from low-confidence logs.
