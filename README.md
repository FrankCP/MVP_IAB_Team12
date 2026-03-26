# FastLex — Legal Search Bot for Russian Law

A Telegram bot that lets you ask questions about Russian legislation in 2 languages (Russian or English) and get answers with actual article citations, using retrieval-augmented generation(RAG) with Ollama LLM.

## What it does

You type something like "who can adopt a child?" and the bot:
1. Searches inside around 25k legal document chunks using semantic similarity (not just keywords)
2. Passes the most relevant articles to Ollama
3. Sends back to the user an answer citing specific articles

## Setup

### 1. Clone and install

```bash
git clone https://github.com/your-repo/fastlex.git
cd fastlex
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Install Ollama and pull a model

```bash
Download from Ollama Website(https://ollama.com/download).

# then pull the model llama3.1
ollama serve
ollama pull llama3.1
```

### 3. Build the database

```bash
python pdf_extractor.py
```

This reads each PDF, parses articles, generates embeddings, and stores everything in ChromaDB.

### 4. Run Telegram Bot

First, you should set your corresponding Token Bot. 
```bash
export TELEGRAM_BOT_TOKEN="your_token_here"
python bot.py
```
Then send questions on Telegram bot chat.

## Notes

- If Ollama isn't running, the bot still works — it just shows articles without using AI
