FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt && python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
