import os
import re
import json
import unicodedata
import requests
from pathlib import Path
from typing import TypedDict
from dotenv import load_dotenv

from rank_bm25 import BM25Okapi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

MOVEDISK_TOKEN = os.getenv("MOVEDISK_TOKEN", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL")
MOVIDESK_PORTAL_URL = os.getenv("MOVIDESK_PORTAL_URL", "").rstrip("/")
BASE_URL = "https://api.movidesk.com/public/v1"
TIMEOUT = 30
TOP_K = 4
CACHE_FILE = Path("articles_cache.json")


def fetch_article_ids(session: requests.Session, token: str) -> list[int]:
    ids = []
    page, page_size = 0, 50
    while True:
        params = {"token": token, "status": 1, "page": page, "pageSize": page_size}
        res = session.get(f"{BASE_URL}/kb/article", params=params, timeout=TIMEOUT)
        res.raise_for_status()
        data = res.json()
        items = data.get("items", [])
        ids.extend(item["id"] for item in items)
        if len(ids) >= data.get("totalSize", 0):
            break
        page += 1
    return ids


def fetch_article_by_id(session: requests.Session, token: str, article_id: int) -> dict:
    res = session.get(f"{BASE_URL}/article/{article_id}", params={"token": token}, timeout=TIMEOUT)
    res.raise_for_status()
    return res.json()


def fetch_all_articles(token: str, progress_callback=None) -> list[dict]:
    if CACHE_FILE.exists():
        articles = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        return articles

    with requests.Session() as session:
        ids = fetch_article_ids(session, token)
        articles = []
        for i, article_id in enumerate(ids, 1):
            try:
                art = fetch_article_by_id(session, token, article_id)
                articles.append(art)
                if progress_callback:
                    progress_callback(i, len(ids), art.get("title", str(article_id)))
            except requests.RequestException:
                if progress_callback:
                    progress_callback(i, len(ids), f"[ignorado] {article_id}")

    CACHE_FILE.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
    return articles


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip accents, then extract word tokens — improves BM25 recall in Portuguese."""
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"\b\w+\b", text)


def _build_links(art: dict) -> str:
    lines = []
    article_id = art.get("id")
    slug = art.get("slug", "")
    if MOVIDESK_PORTAL_URL and article_id:
        lines.append(f"🔗 Ver artigo (requer login no Movidesk): {MOVIDESK_PORTAL_URL}/kb/pt-br/article/{article_id}/{slug}")
    for att in art.get("attachments", []):
        name = att.get("name", "arquivo")
        h = att.get("hash", "")
        if h:
            url = f"{BASE_URL}/attachment?token={MOVEDISK_TOKEN}&hash={h}"
            lines.append(f"📎 Anexo [{name}]: {url}")
    return "\n".join(lines)


class RAGState(TypedDict):
    question: str
    context: list[Document]
    answer: str


PROMPT = ChatPromptTemplate.from_template(
    "Você é um assistente especializado na base de conhecimento da Tradein, "
    "aqui para ajudar a equipe a encontrar informações e resolver dúvidas.\n\n"
    "Estilo de resposta:\n"
    "- Natural e direto, como um colega experiente explicando algo\n"
    "- Para instruções passo a passo, use lista numerada e seja objetivo\n"
    "- Para dúvidas conceituais, explique brevemente o conceito antes dos detalhes\n"
    "- Conciso: sem rodeios, mas sem omitir o que importa\n\n"
    "Regras:\n"
    "1. Use APENAS as informações do contexto abaixo — nunca invente nem complemente com conhecimento externo\n"
    "2. Responda com tudo que o contexto tiver sobre o assunto — não omita partes relevantes\n"
    "3. Se o contexto incluir '🔗 Ver artigo' ou '📎 Anexo', inclua esses links ao final da resposta; "
    "para links de artigos, adicione o aviso: '> ⚠️ É necessário estar logado no Movidesk para acessar o link.'\n"
    "4. Se o contexto for irrelevante para a pergunta, responda exatamente: "
    "'Não encontrei essa informação na base. Tente reformular ou detalhar mais o que precisa.'\n\n"
    "Contexto da base de conhecimento:\n{context}\n\n"
    "Pergunta: {question}\n"
    "Resposta:"
)


def build_rag_graph(articles: list[dict]):
    docs = []
    for art in articles:
        text = art.get("contentText", "").strip()
        if len(text) < 50:
            continue
        links = _build_links(art)
        docs.append(Document(
            page_content=text,
            metadata={
                "article_id": str(art.get("id")),
                "title": art.get("title", "Sem título"),
                "updated_on": str(art.get("updatedDate", "")),
                "category": art.get("categories", [{}])[0].get("name", "") if art.get("categories") else "",
                "links": links,
            },
        ))

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    tokenized = [_tokenize(chunk.page_content) for chunk in chunks]
    bm25 = BM25Okapi(tokenized)

    llm = ChatOpenAI(
        model=OPENROUTER_MODEL,
        temperature=0.2,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
    )

    def retrieve_node(state: RAGState) -> dict:
        tokens = _tokenize(state["question"])
        scores = bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K]
        return {"context": [chunks[i] for i in top_indices]}

    def generate_node(state: RAGState) -> dict:
        parts = []
        for d in state["context"]:
            part = f"[{d.metadata['title']}]\n{d.page_content}"
            if d.metadata.get("links"):
                part += f"\n\n{d.metadata['links']}"
            parts.append(part)
        context = "\n\n---\n\n".join(parts)
        messages = PROMPT.invoke({"context": context, "question": state["question"]})
        response = llm.invoke(messages)
        return {"answer": response.content}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile(), len(docs), len(chunks)
