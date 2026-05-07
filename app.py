import streamlit as st
from datetime import datetime
from pathlib import Path
from main import (
    MOVEDISK_TOKEN,
    OPENROUTER_API_KEY,
    CACHE_FILE,
    fetch_all_articles,
    build_rag_graph,
)

LAST_UPDATED_FILE = Path("last_updated.txt")
GREETING = "Olá! Sou o assistente da base de conhecimento da Tradein. Como posso ajudar?"

st.set_page_config(
    page_title="ABC · Tradein",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_graph():
    if not MOVEDISK_TOKEN:
        return None, "MOVEDISK_TOKEN não configurado no .env", 0, 0
    if not OPENROUTER_API_KEY:
        return None, "OPENROUTER_API_KEY não configurado no .env", 0, 0

    try:
        if not CACHE_FILE.exists():
            progress = st.sidebar.progress(0, text="Conectando à API Movidesk...")

            def on_progress(current, total, title):
                progress.progress(current / total, text=f"[{current}/{total}] {title[:60]}")

            articles = fetch_all_articles(MOVEDISK_TOKEN, progress_callback=on_progress)
            progress.empty()
        else:
            articles = fetch_all_articles(MOVEDISK_TOKEN)
    except Exception as e:
        return None, f"Erro ao buscar artigos: {e}", 0, 0

    if not articles:
        return None, "Nenhum artigo retornado. Verifique o token.", 0, 0

    try:
        graph, n_docs, n_chunks = build_rag_graph(articles)
    except Exception as e:
        return None, f"Erro ao construir índice: {e}", 0, 0

    return graph, None, n_docs, n_chunks


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 ABC Tradein")
    st.divider()

    if st.button("↻  Atualizar base", use_container_width=True):
        CACHE_FILE.unlink(missing_ok=True)
        LAST_UPDATED_FILE.write_text(
            datetime.now().strftime("%d/%m/%Y às %H:%M"), encoding="utf-8"
        )
        st.cache_resource.clear()
        st.rerun()

    if st.button("✕  Limpar conversa", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": GREETING}]
        st.rerun()

    st.divider()
    status_slot = st.empty()


# ── Carregar grafo ─────────────────────────────────────────────────────────────
graph, error, n_docs, n_chunks = load_graph()

last_updated = (
    LAST_UPDATED_FILE.read_text(encoding="utf-8") if LAST_UPDATED_FILE.exists() else "—"
)

if error:
    status_slot.error(f"❌ {error}")
else:
    status_slot.markdown(
        f"**Status:** Pronto  \n"
        f"\n**Artigos:** {n_docs}\n"
        f"\n**Atualizado:** {last_updated}"
    )

# ── Título ──────────────────────────────────────────────────────────────────────
#st.title("🤖 ABC · Tradein")

if error:
    st.error(f"❌ {error}")
    st.stop()

# ── Chat ────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Digite sua pergunta..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        def _stream():
            for chunk, _ in graph.stream(
                {"question": question}, stream_mode="messages"
            ):
                if hasattr(chunk, "content") and chunk.content:
                    yield chunk.content

        try:
            answer = st.write_stream(_stream())
        except Exception as e:
            answer = f"❌ Erro ao consultar o modelo: {e}"
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
