import os
import hashlib
import logging
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    CallbackQueryHandler, filters, ContextTypes
)
from rag_engine import RAGEngine

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "your_tgbot_token_shouldbehere")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

engine: RAGEngine = None
user_filters: dict[int, str] = {}   # user_id -> code name filter
user_mode: dict[int, str] = {}      # user_id -> "rag" or "search"

# translate code names for english users
CODE_EN = {
    'Семейный кодекс': 'Family Code', 'Гражданский кодекс': 'Civil Code',
    'Уголовный кодекс': 'Criminal Code', 'Трудовой кодекс': 'Labor Code',
    'Налоговый кодекс': 'Tax Code', 'Жилищный кодекс': 'Housing Code',
    'Земельный кодекс': 'Land Code', 'Административный кодекс': 'Admin Offenses Code',
    'Арбитражный процессуальный кодекс': 'Arbitration Procedure Code',
    'Гражданский процессуальный кодекс': 'Civil Procedure Code',
    'Уголовно-процессуальный кодекс': 'Criminal Procedure Code',
    'Уголовно-исполнительный кодекс': 'Penal Enforcement Code',
    'Бюджетный кодекс': 'Budget Code', 'Водный кодекс': 'Water Code',
    'Воздушный кодекс': 'Air Code', 'Градостроительный кодекс': 'Urban Planning Code',
    'Лесной кодекс': 'Forest Code', 'Таможенный кодекс': 'Customs Code',
    'Конституция РФ': 'Constitution of the RF',
    'ФЗ О полиции': 'Law on Police', 'ФЗ О банкротстве': 'Law on Bankruptcy',
    'ФЗ О защите прав потребителей': 'Consumer Protection Law',
    'ФЗ О контрактной системе (44-ФЗ)': 'Public Procurement Law (44-FZ)',
    'ФЗ О закупках (223-ФЗ)': 'Procurement Law (223-FZ)',
    'ФЗ Об охране здоровья': 'Health Protection Law',
    'ФЗ О персональных данных': 'Personal Data Law',
    'ФЗ Об образовании': 'Education Law',
}

def tr_code(name, lang):
    return CODE_EN.get(name, name) if lang == 'en' else name

MAX_MSG = 4000

# telegram limits callback_data to 64 bytes, and cyrillic is 2 bytes per char
# so we hash everything to keep it short
_cb_cache: dict[str, tuple[str, str]] = {}

def make_cb(code, num):
    raw = f"{code}|{num}"
    h = hashlib.md5(raw.encode('utf-8')).hexdigest()[:12]
    _cb_cache[h] = (code, num)
    return f"a_{h}"

def resolve_cb(data):
    return _cb_cache.get(data[2:], ('', data[2:]))

def truncate(text, n=800):
    return text[:n] + "..." if len(text) > n else text


# --- commands ---

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    stats = ""
    if engine:
        s = engine.get_code_stats()
        if s:
            stats = "\n📚 <b>Loaded:</b>\n"
            for name, count in sorted(s.items()):
                stats += f"   • {name}: {count}\n"

    await update.message.reply_text(
        "⚡ <b>FastLex — Legal Search Bot</b>\n\n"
        "Ask any question about Russian law in Russian or English.\n"
        f"{stats}\n"
        "<b>Commands:</b>\n"
        "/rag — AI answers with sources (default)\n"
        "/search — just find articles, no AI\n"
        "/codes — list loaded codes\n"
        "/filter — search in one code only\n"
        "/reset — search all codes\n"
        "/help — more info",
        parse_mode='HTML'
    )

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = context.user_data.get('last_lang', 'ru')
    mode = user_mode.get(update.effective_user.id, "rag")
    m = "RAG (AI answers)" if mode == "rag" else "Search only"
    await update.message.reply_text(
        f"ℹ️ <b>FastLex Help</b>\n\n"
        f"Current mode: <b>{m}</b>\n\n"
        "In <b>RAG mode</b>, you ask a question and get an AI-generated answer "
        "that cites specific articles. In <b>search mode</b>, you just get "
        "a list of relevant articles.\n\n"
        "The bot understands both Russian and English. Ask in English "
        "and everything comes back in English.\n\n"
        "Use /filter to narrow down to one code, /reset to search all.",
        parse_mode='HTML'
    )

async def set_rag(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_mode[update.effective_user.id] = "rag"
    await update.message.reply_text("📝 RAG mode on. Ask a question to get an AI answer with sources.")

async def set_search(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_mode[update.effective_user.id] = "search"
    await update.message.reply_text("🔍 Search mode on. Type keywords to find articles.")

async def list_codes(update: Update, context: ContextTypes.DEFAULT_TYPE):
    stats = engine.get_code_stats()
    if not stats:
        await update.message.reply_text("No codes loaded.")
        return
    text = "📚 <b>Loaded codes:</b>\n\n"
    for name, count in sorted(stats.items()):
        text += f"📕 {name} — {count} chunks\n"
    f = user_filters.get(update.effective_user.id)
    text += f"\nFilter: <b>{f}</b>" if f else "\nSearching all codes"
    await update.message.reply_text(text, parse_mode='HTML')

async def set_filter(update: Update, context: ContextTypes.DEFAULT_TYPE):
    codes = engine.get_available_codes()
    if not codes:
        await update.message.reply_text("Nothing loaded yet.")
        return
    kb = [[InlineKeyboardButton(f"📕 {c}", callback_data=f"filter_{c[:50]}")] for c in codes]
    kb.append([InlineKeyboardButton("🌐 All codes", callback_data="filter_ALL")])
    await update.message.reply_text("Pick a code:", parse_mode='HTML', reply_markup=InlineKeyboardMarkup(kb))

async def reset_filter(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_filters.pop(update.effective_user.id, None)
    await update.message.reply_text("🌐 Filter cleared.")


# --- message handling ---

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.message.text
    if not query or len(query.strip()) < 2:
        await update.message.reply_text("Type at least 2 characters.")
        return

    uid = update.effective_user.id
    mode = user_mode.get(uid, "rag")
    cf = user_filters.get(uid)

    if mode == "rag":
        await do_rag(update, context, query, cf)
    else:
        await do_search(update, context, query, cf)


async def do_rag(update, context, query, code_filter=None):
    wait = await update.message.reply_text("🧠 Thinking...")

    result = engine.ask(query, top_n=7, code_filter=code_filter)
    lang = result.get('language', 'ru')
    context.user_data['last_lang'] = lang

    if not result['results']:
        msg = "❌ Nothing found. Try rephrasing." if lang == 'en' else "❌ Ничего не найдено. Попробуйте иначе."
        await wait.edit_text(msg)
        return

    resp = ""
    if result['answer']:
        label = "FastLex Answer" if lang == 'en' else "Ответ FastLex"
        resp += f"🤖 <b>{label}:</b>\n\n{result['answer']}\n\n━━━━━━━━━━━━━━━━━━\n"
    else:
        msg = "⚠️ <i>LLM unavailable, showing articles only.</i>\n\n" if lang == 'en' else "⚠️ <i>LLM недоступен.</i>\n\n"
        resp += msg

    # translate source titles in one batch if english
    titles = {}
    if lang == 'en' and result['results']:
        raw = "\n".join(f"{i+1}. {r['article']['title'][:60]}" for i, r in enumerate(result['results'][:5]))
        translated = engine.translate_text(raw, target_lang='en')
        for i, line in enumerate(translated.strip().split('\n')):
            clean = line.strip()
            if clean and clean[0].isdigit() and '.' in clean[:4]:
                clean = clean.split('.', 1)[1].strip()
            titles[i] = clean

    resp += f"📚 <b>{'Sources' if lang == 'en' else 'Источники'}:</b>\n\n"
    kb = []
    al = 'Art' if lang == 'en' else 'Ст'

    for i, res in enumerate(result['results'][:5]):
        art = res['article']
        code_ru = art.get('code_name', '')
        cd = tr_code(code_ru, lang)
        title = titles.get(i, art['title']) if lang == 'en' else art['title']
        resp += f"{i+1}. {res['match_type']} ({res['score']:.0%})\n   📕 {cd} — {al}. {art['number']}. {title}\n\n"
        kb.append([InlineKeyboardButton(f"📖 {cd[:20]} {al}.{art['number']}", callback_data=make_cb(code_ru, art['number']))])

    if len(resp) > MAX_MSG:
        resp = resp[:MAX_MSG] + "\n..."
    await wait.edit_text(resp, parse_mode='HTML', reply_markup=InlineKeyboardMarkup(kb) if kb else None)


async def do_search(update, context, query, code_filter=None):
    lang = engine._detect_language(query)
    context.user_data['last_lang'] = lang

    await update.message.reply_text("🔎 Searching..." if lang == 'en' else "🔎 Поиск...")

    results = engine.semantic_search(query, top_n=7, code_filter=code_filter, language=lang)
    if not results:
        msg = f"❌ No results for: <b>{query}</b>" if lang == 'en' else f"❌ Не найдено: <b>{query}</b>"
        await update.message.reply_text(msg, parse_mode='HTML')
        return

    al = 'Art' if lang == 'en' else 'Ст'
    resp = f"🔎 <b>{query}</b>\n{'Found' if lang == 'en' else 'Найдено'}: {len(results)}\n\n"
    kb = []

    for res in results:
        art = res['article']
        cd = tr_code(art.get('code_name', ''), lang)
        resp += f"{res['match_type']} ({res['score']:.0%})\n📕 {cd} — {al}. {art['number']}. {art['title']}\n\n"
        kb.append([InlineKeyboardButton(
            f"📖 {cd[:20]} {al}.{art['number']}",
            callback_data=make_cb(art.get('code_name', ''), art['number'])
        )])

    if len(resp) > MAX_MSG:
        resp = resp[:MAX_MSG] + "\n..."
    await update.message.reply_text(resp, parse_mode='HTML', reply_markup=InlineKeyboardMarkup(kb))


# --- callbacks ---

async def cb_filter(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    code = q.data[7:]
    uid = update.effective_user.id

    if code == "ALL":
        user_filters.pop(uid, None)
        await q.edit_message_text("🌐 Searching all codes.", parse_mode='HTML')
    else:
        user_filters[uid] = code
        await q.edit_message_text(f"📕 Filter: <b>{code}</b>\n/reset to clear", parse_mode='HTML')


async def cb_article(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()

    code_hint, art_num = resolve_cb(q.data)
    lang = context.user_data.get('last_lang', 'ru')

    article = engine.get_article_by_number(art_num, code_name=code_hint if code_hint else None)
    if not article:
        await q.edit_message_text("❌ Article not found." if lang == 'en' else "❌ Статья не найдена.")
        return

    code_ru = article.get('code_name', '')
    cd = tr_code(code_ru, lang)
    al = 'Art' if lang == 'en' else 'Статья'

    if lang == 'en':
        # show loading while translating
        await q.edit_message_text(f"📕 <b>{cd}</b>\n📌 <b>{al} {article['number']}.</b>\n\n⏳ <i>Loading...</i>", parse_mode='HTML')

        to_translate = f"Article title: {article['title']}\n"
        if article.get('section'): to_translate += f"Section: {article['section']}\n"
        if article.get('chapter'): to_translate += f"Chapter: {article['chapter']}\n"
        to_translate += f"\nArticle text:\n{truncate(article.get('body', ''), 2500)}"

        translated = engine.translate_text(to_translate, target_lang='en')
        resp = f"📕 <b>{cd}</b>\n📌 <b>{al} {article['number']}.</b>\n\n{translated}\n"
    else:
        resp = f"📕 <b>{cd}</b>\n📌 <b>{al} {article['number']}.</b> {article['title']}\n"
        if article.get('section'): resp += f"📂 {article['section']}\n"
        if article.get('chapter'): resp += f"📁 {article['chapter']}\n"
        resp += f"\n{truncate(article.get('body', ''), 3000)}\n"

    # related articles
    related = engine.get_related_articles(art_num, code_name=code_ru, top_n=3)
    kb = []
    if related:
        rl = 'Art' if lang == 'en' else 'Ст'
        resp += f"\n🔗 <b>{'Related' if lang == 'en' else 'Связанные статьи'}:</b>\n"

        # translate related titles in one go
        rel_titles = {}
        if lang == 'en':
            raw = "\n".join(f"{i+1}. {r['article']['title'][:50]}" for i, r in enumerate(related))
            tr = engine.translate_text(raw, target_lang='en')
            for i, line in enumerate(tr.strip().split('\n')):
                clean = line.strip()
                if clean and clean[0].isdigit() and '.' in clean[:4]:
                    clean = clean.split('.', 1)[1].strip()
                rel_titles[i] = clean

        for i, r in enumerate(related):
            ra = r['article']
            rc = tr_code(ra.get('code_name', ''), lang)
            title = rel_titles.get(i, ra['title'][:40]) if lang == 'en' else ra['title'][:40]
            resp += f"   📎 {rc} — {rl}. {ra['number']}. {title} ({r['score']:.0%})\n"
            kb.append([InlineKeyboardButton(f"📎 {rc[:20]} {rl}.{ra['number']}", callback_data=make_cb(ra.get('code_name', ''), ra['number']))])

    kb.append([InlineKeyboardButton("🔍 New search" if lang == 'en' else "🔍 Новый поиск", callback_data="new_search")])

    if len(resp) > MAX_MSG:
        resp = resp[:MAX_MSG] + "\n..."
    await q.edit_message_text(resp, parse_mode='HTML', reply_markup=InlineKeyboardMarkup(kb))


async def cb_new_search(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    lang = context.user_data.get('last_lang', 'ru')
    msg = "🔎 Type your question:" if lang == 'en' else "🔎 Введите вопрос:"
    await q.edit_message_text(msg)


# --- main ---

def main():
    global engine

    if BOT_TOKEN == "YOUR_TOKEN_HERE":
        print("Set your bot token: export TELEGRAM_BOT_TOKEN='...'")
        return

    db_path = os.path.join(os.path.dirname(__file__) or '.', "chroma_db")
    if not os.path.exists(db_path):
        print("No database found. Run pdf_extractor.py first.")
        return

    print("Starting FastLex...")
    engine = RAGEngine(db_path=db_path, ollama_url=OLLAMA_URL, ollama_model=OLLAMA_MODEL)

    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("rag", set_rag))
    app.add_handler(CommandHandler("search", set_search))
    app.add_handler(CommandHandler("codes", list_codes))
    app.add_handler(CommandHandler("filter", set_filter))
    app.add_handler(CommandHandler("reset", reset_filter))

    app.add_handler(CallbackQueryHandler(cb_filter, pattern=r"^filter_"))
    app.add_handler(CallbackQueryHandler(cb_article, pattern=r"^a_"))
    app.add_handler(CallbackQueryHandler(cb_new_search, pattern=r"^new_search$"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("\nFastLex is running. Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()