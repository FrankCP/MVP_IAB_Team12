import re
import json
import os
import hashlib
import pdfplumber


import chromadb
from chromadb.utils import embedding_functions


def extract_text_from_pdf(pdf_path: str) -> str:
    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"
    return full_text


def detect_code_name(text: str, filename: str) -> str:
    """
    Tries to figure out which law/code this PDF contains.
    Checks the first 3000 chars for known patterns, falls back to filename.
    """
    header = text[:3000]

    # known russian codes
    code_patterns = {
        'Семейный кодекс': r'Семейный\s+кодекс',
        'Гражданский кодекс': r'Гражданский\s+кодекс',
        'Уголовный кодекс': r'Уголовный\s+кодекс',
        'Трудовой кодекс': r'Трудовой\s+кодекс',
        'Налоговый кодекс': r'Налоговый\s+кодекс',
        'Жилищный кодекс': r'Жилищный\s+кодекс',
        'Земельный кодекс': r'Земельный\s+кодекс',
        'Административный кодекс': r'Кодекс.*об\s+административных',
        'Арбитражный процессуальный кодекс': r'Арбитражный\s+процессуальный\s+кодекс',
        'Гражданский процессуальный кодекс': r'Гражданский\s+процессуальный\s+кодекс',
        'Уголовно-процессуальный кодекс': r'Уголовно-процессуальный\s+кодекс',
        'Уголовно-исполнительный кодекс': r'Уголовно-исполнительный\s+кодекс',
        'Бюджетный кодекс': r'Бюджетный\s+кодекс',
        'Водный кодекс': r'Водный\s+кодекс',
        'Воздушный кодекс': r'Воздушный\s+кодекс',
        'Градостроительный кодекс': r'Градостроительный\s+кодекс',
        'Лесной кодекс': r'Лесной\s+кодекс',
        'Таможенный кодекс': r'Таможенный\s+кодекс',
        'Кодекс торгового мореплавания': r'Кодекс\s+торгового\s+мореплавания',
        'Кодекс внутреннего водного транспорта': r'Кодекс\s+внутреннего\s+водного\s+транспорта',
        'Кодекс административного судопроизводства': r'Кодекс\s+административного\s+судопроизводства',
    }

    for name, pattern in code_patterns.items():
        if re.search(pattern, header, re.IGNORECASE):
            return name

    # federal laws - flatten linebreaks first bc titles sometimes wrap across lines
    header_flat = re.sub(r'\s+', ' ', header)

    fz_patterns = {
        'ФЗ О полиции': r'О\s+полиции',
        'ФЗ О банкротстве': r'О\s+несостоятельности\s*\(банкротстве\)',
        'ФЗ О защите прав потребителей': r'О\s+защите\s+прав\s+потребителей',
        'ФЗ О контрактной системе (44-ФЗ)': r'О\s+контрактной\s+системе\s+в\s+сфере\s+закупок',
        'ФЗ О закупках (223-ФЗ)': r'О\s+закупках\s+товаров.{0,50}отдельными\s+видами',
        'ФЗ Об охране здоровья': r'Об\s+основах\s+охраны\s+здоровья',
        'ФЗ О бухучёте': r'О\s+бухгалтерском\s+учёте|О\s+бухгалтерском\s+учете',
        'ФЗ Об исполнительном производстве': r'Об\s+исполнительном\s+производстве',
        'ФЗ О персональных данных': r'О\s+персональных\s+данных',
        'ФЗ О СМИ': r'О\s+средствах\s+массовой\s+информации',
        'ФЗ Об образовании': r'Об\s+образовании\s+в\s+Российской',
        'ФЗ О воинской обязанности': r'О\s+воинской\s+обязанности',
        'ФЗ О гражданстве': r'О\s+гражданстве\s+Российской',
        'ФЗ О ветеранах': r'О\s+ветеранах',
        'ФЗ О госслужбе': r'О\s+государственной\s+гражданской\s+службе',
        'ФЗ Об ООО': r'Об\s+обществах\s+с\s+ограниченной\s+ответственностью',
        'ФЗ Об АО': r'Об\s+акционерных\s+обществах',
        'ФЗ О лицензировании': r'О\s+лицензировании\s+отдельных\s+видов',
        'Конституция РФ': r'Конституция\s+Российской\s+Федерации',
    }

    for name, pattern in fz_patterns.items():
        if re.search(pattern, header_flat, re.IGNORECASE):
            return name

    # try to grab the title from quotes
    fz_match = re.search(r'[Фф]едеральный\s+закон\s*[«"](.+?)[»"]', header_flat)
    if fz_match:
        full_name = fz_match.group(1).strip()
        if len(full_name) > 50:
            full_name = full_name[:50] + '...'
        return f"ФЗ {full_name}"

    # maybe just has the law number
    nfz_match = re.search(r'N\s*(\d+)-ФЗ', header_flat)
    if nfz_match:
        return f"ФЗ №{nfz_match.group(1)}-ФЗ"

    # last resort - use the filename
    base = os.path.splitext(os.path.basename(filename))[0]
    base = re.sub(r'(?i)garant[_\s]*', '', base)
    base = base.replace('_', ' ').replace('-', ' ').strip()
    return base.title() if base else "Unknown document"


def parse_articles(full_text: str, code_name: str) -> list[dict]:
    """Split full text into individual articles with section/chapter info."""
    articles = []
    current_section = ""
    current_chapter = ""

    section_pattern = re.compile(r'Раздел\s+([IVXLCDM]+)\.\s*(.+?)(?=\n)', re.IGNORECASE)
    chapter_pattern = re.compile(r'Глава\s+(\d+)\.\s*(.+?)(?=\n)', re.IGNORECASE)

    # matches "Статья 127." or "Статья 12.1." and grabs everything until the next one
    article_pattern = re.compile(
        r'(Статья\s+(\d+(?:\.\d+)?)\.\s*(.+?))\n(.*?)(?=Статья\s+\d+(?:\.\d+)?\.|$)',
        re.DOTALL
    )

    section_positions = [
        {'pos': m.start(), 'number': m.group(1), 'title': m.group(2).strip()}
        for m in section_pattern.finditer(full_text)
    ]
    chapter_positions = [
        {'pos': m.start(), 'number': m.group(1), 'title': m.group(2).strip()}
        for m in chapter_pattern.finditer(full_text)
    ]

    for m in article_pattern.finditer(full_text):
        art_pos = m.start()
        art_number = m.group(2)
        art_title = m.group(3).strip()
        art_body = m.group(4).strip()

        # walk backwards to find which section/chapter we're in
        for sec in reversed(section_positions):
            if sec['pos'] < art_pos:
                current_section = f"Раздел {sec['number']}. {sec['title']}"
                break
        for chap in reversed(chapter_positions):
            if chap['pos'] < art_pos:
                current_chapter = f"Глава {chap['number']}. {chap['title']}"
                break

        # clean up whitespace and stray headers that ended up in the body
        art_body = re.sub(r'\s+', ' ', art_body).strip()
        art_body = re.sub(r'Раздел\s+[IVXLCDM]+\..*?(?=\d+\.|\Z)', '', art_body).strip()
        art_body = re.sub(r'Глава\s+\d+\..*?(?=\d+\.|\Z)', '', art_body).strip()

        articles.append({
            'number': art_number,
            'title': art_title,
            'body': art_body,
            'section': current_section,
            'chapter': current_chapter,
            'code_name': code_name,
            'full_text': f"Статья {art_number}. {art_title}\n{art_body}",
        })

    return articles


def chunk_article(article: dict, max_chars: int = 1500) -> list[dict]:
    """Break long articles into smaller pieces. Short ones pass through unchanged."""
    text = article['full_text']
    if len(text) <= max_chars:
        return [article]

    # try to split on numbered points (1. 2. 3.)
    parts = re.split(r'(?=\d+\.\s)', article['body'])
    chunks = []
    current_chunk = ""
    chunk_idx = 0

    for part in parts:
        if len(current_chunk) + len(part) > max_chars and current_chunk:
            chunks.append({
                **article,
                'full_text': f"Статья {article['number']}. {article['title']} (часть {chunk_idx + 1})\n{current_chunk.strip()}",
                'chunk_id': chunk_idx,
            })
            current_chunk = part
            chunk_idx += 1
        else:
            current_chunk += " " + part

    if current_chunk.strip():
        chunks.append({
            **article,
            'full_text': f"Статья {article['number']}. {article['title']} (часть {chunk_idx + 1})\n{current_chunk.strip()}",
            'chunk_id': chunk_idx,
        })

    return chunks if chunks else [article]


def init_vector_db(db_path: str = "./chroma_db", reset: bool = False):
    """Set up ChromaDB connection. reset=True wipes everything first."""
    print("Loading embedding model (takes a moment first time)...")
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    client = chromadb.PersistentClient(path=db_path)

    if reset:
        try:
            client.delete_collection("laws")
            print("Cleared old database")
        except Exception:
            pass
        collection = client.create_collection(
            name="laws", embedding_function=ef,
            metadata={"hnsw:space": "cosine"}
        )
    else:
        try:
            collection = client.get_collection(name="laws", embedding_function=ef)
            print(f"Connected to existing db ({collection.count()} docs)")
        except Exception:
            collection = client.create_collection(
                name="laws", embedding_function=ef,
                metadata={"hnsw:space": "cosine"}
            )
            print("Created new database")

    return client, collection


def add_to_db(articles: list[dict], collection, code_name: str):
    """Chunk articles and write them to ChromaDB. Handles duplicates."""
    all_chunks = []
    for art in articles:
        all_chunks.extend(chunk_article(art))

    print(f"   {len(articles)} articles -> {len(all_chunks)} chunks")

    # use md5 hash for unique ids - avoids the cyrillic encoding issues
    seen = set()
    unique = []
    for chunk in all_chunks:
        cid = chunk.get('chunk_id', 0)
        raw = f"{chunk['code_name']}|art{chunk['number']}|c{cid}"
        doc_id = f"doc_{hashlib.md5(raw.encode('utf-8')).hexdigest()[:10]}"
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append((doc_id, chunk))

    skipped = len(all_chunks) - len(unique)
    if skipped > 0:
        print(f"   Skipped {skipped} duplicates")

    # batch insert, 100 at a time
    for i in range(0, len(unique), 100):
        batch = unique[i:i + 100]
        ids = [d for d, _ in batch]
        docs = [c['full_text'] for _, c in batch]
        metas = [{
            'code_name': c['code_name'],
            'article_number': c['number'],
            'article_title': c['title'],
            'section': c.get('section', ''),
            'chapter': c.get('chapter', ''),
            'chunk_id': str(c.get('chunk_id', 0)),
        } for _, c in batch]

        try:
            collection.add(ids=ids, documents=docs, metadatas=metas)
        except Exception:
            collection.upsert(ids=ids, documents=docs, metadatas=metas)

    print(f"   Wrote {len(unique)} chunks (total in db: {collection.count()})")
    return len(unique)


def extract_single_pdf(pdf_path: str) -> list[dict]:
    print(f"Reading: {pdf_path}")
    text = extract_text_from_pdf(pdf_path)
    print(f"   {len(text)} chars extracted")

    code_name = detect_code_name(text, pdf_path)
    print(f"   Detected: {code_name}")

    articles = parse_articles(text, code_name)
    print(f"   {len(articles)} articles found")
    return articles


def extract_all_pdfs(pdf_dir: str = "pdfs", db_path: str = "./chroma_db"):
    """Goes through all PDFs one by one, saving to db after each file."""
    if not os.path.exists(pdf_dir):
        os.makedirs(pdf_dir)
        print(f"Created '{pdf_dir}/' - put your PDF files there and run again.")
        return

    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"No PDFs in '{pdf_dir}/'")
        return

    print(f"Found {len(pdf_files)} PDFs")
    print("=" * 60)

    client, collection = init_vector_db(db_path, reset=True)
    stats = {}
    failed = []
    all_json = []  # keep a json copy too, just in case

    for idx, pdf_file in enumerate(sorted(pdf_files), 1):
        pdf_path = os.path.join(pdf_dir, pdf_file)
        print(f"\n[{idx}/{len(pdf_files)}] {pdf_file}")
        print("-" * 40)

        try:
            articles = extract_single_pdf(pdf_path)
            if not articles:
                print("   Nothing found, skipping")
                continue

            code_name = articles[0]['code_name']
            add_to_db(articles, collection, code_name)
            stats[code_name] = stats.get(code_name, 0) + len(articles)
            all_json.extend(articles)
            del articles

        except Exception as e:
            print(f"   ERROR: {e}")
            failed.append(pdf_file)

    if all_json:
        with open("articles.json", 'w', encoding='utf-8') as f:
            json.dump(all_json, f, ensure_ascii=False, indent=2)

    # summary
    print("\n" + "=" * 60)
    total = sum(stats.values())
    print(f"Done. {len(pdf_files) - len(failed)}/{len(pdf_files)} files, {total} articles, {collection.count()} chunks\n")
    for name, count in sorted(stats.items()):
        print(f"   {name}: {count}")
    if failed:
        print(f"\nFailed: {', '.join(failed)}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        # add a single file to existing db
        client, collection = init_vector_db("./chroma_db", reset=False)
        articles = extract_single_pdf(sys.argv[1])
        if articles:
            add_to_db(articles, collection, articles[0]['code_name'])
            with open("articles.json", 'w', encoding='utf-8') as f:
                json.dump(articles, f, ensure_ascii=False, indent=2)
    else:
        extract_all_pdfs()