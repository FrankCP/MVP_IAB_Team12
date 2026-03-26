import os
import re
import requests
import json

import chromadb
from chromadb.utils import embedding_functions


class RAGEngine:
    def __init__(self, db_path="./chroma_db", ollama_url="http://localhost:11434",
                 ollama_model="llama3.1", embedding_model="paraphrase-multilingual-MiniLM-L12-v2"):
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model

        print("Loading embeddings...")
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)

        print("Connecting to vector db...")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name="laws", embedding_function=self.ef)
        print(f"Loaded {self.collection.count()} documents")

        self._check_ollama()

    def _check_ollama(self):
        try:
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m['name'] for m in resp.json().get('models', [])]
                if any(self.ollama_model in m for m in models):
                    print(f"Ollama ready, model '{self.ollama_model}' found")
                else:
                    print(f"Ollama is up but '{self.ollama_model}' not found. Run: ollama pull {self.ollama_model}")
        except requests.ConnectionError:
            print("Ollama not running. Bot will work in search-only mode.")

    def _detect_language(self, text: str) -> str:
        """Simple heuristic - if more cyrillic chars than latin, it's russian."""
        cyr = len(re.findall(r'[а-яёА-ЯЁ]', text))
        lat = len(re.findall(r'[a-zA-Z]', text))
        return 'ru' if cyr > lat else 'en'

    def semantic_search(self, query, top_n=7, code_filter=None, language="ru"):
        where = {"code_name": code_filter} if code_filter else None

        results = self.collection.query(
            query_texts=[query], n_results=top_n,
            where=where, include=["documents", "metadatas", "distances"]
        )

        articles = []
        if results and results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                meta = results['metadatas'][0][i]
                similarity = 1 - results['distances'][0][i]
                articles.append({
                    'article': {
                        'number': meta.get('article_number', ''),
                        'title': meta.get('article_title', ''),
                        'body': doc,
                        'section': meta.get('section', ''),
                        'chapter': meta.get('chapter', ''),
                        'code_name': meta.get('code_name', ''),
                        'full_text': doc,
                    },
                    'score': similarity,
                    'match_type': self._score_label(similarity, language),
                })
        return articles

    def _score_label(self, score, language="ru"):
        if language == 'en':
            if score >= 0.85: return '✅ Highly relevant'
            if score >= 0.65: return '🔍 Relevant'
            if score >= 0.45: return '🔄 Possibly related'
            return '💡 Indirectly related'
        else:
            if score >= 0.85: return '✅ Высокая релевантность'
            if score >= 0.65: return '🔍 Релевантно'
            if score >= 0.45: return '🔄 Возможно связано'
            return '💡 Косвенно связано'

    def generate_answer(self, query, context_articles, language=None):
        if language is None:
            language = self._detect_language(query)

        # build context from top articles
        context_parts = []
        for i, result in enumerate(context_articles[:5]):
            art = result['article']
            context_parts.append(
                f"[{i+1}] {art['code_name']} — Статья {art['number']}. "
                f"{art['title']}\n{art['body'][:1000]}"
            )
        context_text = "\n\n".join(context_parts)

        if language == 'en':
            system_prompt = (
                "You are FastLex, a legal assistant for Russian Federation legislation. "
                "Answer ONLY based on the provided articles. "
                "IMPORTANT: Translate EVERYTHING to English — including article names, legal terms, "
                "and code names when citing them. For example use 'Family Code Art. 127' not "
                "'Семейный кодекс Ст. 127'. Common translations: Семейный кодекс = Family Code, "
                "Гражданский кодекс = Civil Code, Уголовный кодекс = Criminal Code, "
                "Трудовой кодекс = Labor Code, Конституция РФ = Constitution of the RF. "
                "If the articles don't have the answer, say so. Be concise. "
                "Do not make up information."
            )
            user_prompt = f"Based on these articles of Russian law:\n\n{context_text}\n\nAnswer: {query}"
        else:
            system_prompt = (
                "Ты — юридический помощник FastLex по законодательству РФ. "
                "Отвечай ТОЛЬКО на основе предоставленных статей. "
                "Указывай номер статьи и кодекс. Кратко и по существу. "
                "Не придумывай то, чего нет в контексте."
            )
            user_prompt = f"На основе этих статей:\n\n{context_text}\n\nОтветь: {query}"

        try:
            resp = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": user_prompt,
                    "system": system_prompt,
                    "stream": False,
                    "options": {"temperature": 0.3, "top_p": 0.9, "num_predict": 1024}
                },
                timeout=120
            )
            if resp.status_code == 200:
                return resp.json().get('response', '').strip()
        except (requests.ConnectionError, requests.Timeout):
            pass
        except Exception as e:
            print(f"LLM error: {e}")
        return None

    def ask(self, query, top_n=7, code_filter=None):
        """Full RAG pipeline: detect language -> search -> generate answer."""
        language = self._detect_language(query)
        results = self.semantic_search(query, top_n=top_n, code_filter=code_filter, language=language)

        if not results:
            return {'answer': None, 'results': [], 'query': query, 'language': language}

        answer = self.generate_answer(query, results, language=language)
        return {'answer': answer, 'results': results, 'query': query, 'language': language}

    def get_article_by_number(self, article_number, code_name=None):
        """Direct lookup by article number (not semantic). Used when user clicks a button."""
        where = {"article_number": article_number}
        if code_name:
            where = {"$and": [{"article_number": article_number}, {"code_name": code_name}]}

        try:
            results = self.collection.get(where=where, include=["documents", "metadatas"])
        except Exception:
            try:
                results = self.collection.get(
                    where={"article_number": article_number},
                    include=["documents", "metadatas"]
                )
            except Exception:
                return None

        if not results or not results['documents']:
            return None

        # if the article was split into chunks, stitch them back together
        combined = ""
        meta = results['metadatas'][0]
        chunks = sorted(zip(results['documents'], results['metadatas']),
                       key=lambda x: int(x[1].get('chunk_id', '0')))

        for doc, m in chunks:
            if code_name and m.get('code_name', '') != code_name:
                continue
            combined += doc + "\n"
            meta = m

        if not combined.strip():
            return None

        return {
            'number': meta.get('article_number', article_number),
            'title': meta.get('article_title', ''),
            'body': combined.strip(),
            'section': meta.get('section', ''),
            'chapter': meta.get('chapter', ''),
            'code_name': meta.get('code_name', ''),
            'full_text': combined.strip(),
        }

    def get_related_articles(self, article_number, code_name=None, top_n=3):
        """Find articles similar to a given one by searching with its own text."""
        article = self.get_article_by_number(article_number, code_name)
        if not article:
            return []

        results = self.semantic_search(article['full_text'][:500], top_n=top_n + 5)

        # filter out the article itself
        related = []
        for r in results:
            if r['article']['number'] != article_number:
                r['match_type'] = '📎 Связанная статья'
                related.append(r)
                if len(related) >= top_n:
                    break
        return related

    def get_available_codes(self):
        data = self.collection.get(include=["metadatas"])
        return sorted(set(m.get('code_name', '?') for m in data['metadatas']))

    def get_code_stats(self):
        data = self.collection.get(include=["metadatas"])
        stats = {}
        for m in data['metadatas']:
            name = m.get('code_name', '?')
            stats[name] = stats.get(name, 0) + 1
        return stats

    def translate_text(self, text, target_lang="en"):
        """Send text through ollama for translation. Returns original if it fails."""
        if target_lang == "ru":
            return text

        try:
            resp = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": f"Translate this Russian legal text to English. Output ONLY the translation, nothing else. No introductions.\n\n{text[:3000]}",
                    "system": "You are a legal translator. Output only the translated text. Never say 'Here is the translation' or similar.",
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 2048}
                },
                timeout=120
            )
            if resp.status_code == 200:
                result = resp.json().get('response', text).strip()
                # strip the preamble that llama sometimes adds anyway
                for p in ["Here is the translation", "Here's the translation", "Translation:", "Translated text:", "Below is"]:
                    if result.lower().startswith(p.lower()):
                        result = result[len(p):].lstrip(':').lstrip('\n').strip()
                return result
        except Exception:
            pass
        return text