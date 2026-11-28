import os
import sys
import time
from datetime import datetime

# Ensure Python finds the 'src' directory relative to app.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from src.analytics_db import log_interaction, set_feedback
from src.chat_features import generate_doc_insights
from src.document_loader import process_and_split_pdf
from src.rag_chain import build_rag_chain
from src.utils import format_sources, friendly_error, trim_history
from src.vectorstore import create_vectorstore

# --------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="RAG Bot | Document Q&A",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# NOTE: Groq periodically decommissions older models (see
# https://console.groq.com/docs/deprecations). llama3-70b-8192 and
# mixtral-8x7b-32768 are both gone. The options below use Groq's current
# production models as of late 2026.
MODEL_OPTIONS = {
    "GPT-OSS 20B (Fast)": "openai/gpt-oss-20b",
    "GPT-OSS 120B (Best quality)": "openai/gpt-oss-120b",
    "Llama 3.3 70B": "llama-3.3-70b-versatile",
}

# --------------------------------------------------------------------------------------
# Theme (light / dark, high-contrast)
# --------------------------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

THEMES = {
    "Dark": {
        "bg": "#0f1117", "bg2": "#14161f", "sidebar_bg": "#12141c",
        "text": "#f3f4f6", "subtext": "#c4c9d4", "border": "rgba(255,255,255,0.14)",
        "card_bg": "rgba(255,255,255,0.06)", "accent": "#a78bfa",
        "chip_bg": "rgba(167,139,250,0.18)", "chip_text": "#ddd6fe", "chip_border": "rgba(167,139,250,0.4)",
        "input_bg": "#1c1f2b",
    },
    "Light": {
        "bg": "#f7f7fb", "bg2": "#ffffff", "sidebar_bg": "#ffffff",
        "text": "#1a1a2e", "subtext": "#52525b", "border": "rgba(0,0,0,0.10)",
        "card_bg": "#ffffff", "accent": "#6d28d9",
        "chip_bg": "rgba(109,40,217,0.10)", "chip_text": "#5b21b6", "chip_border": "rgba(109,40,217,0.3)",
        "input_bg": "#ffffff",
    },
}
T = THEMES[st.session_state.theme]

st.markdown(f"""
<style>
    .stApp {{
        background: linear-gradient(180deg, {T['bg']} 0%, {T['bg2']} 100%);
        color: {T['text']};
    }}

    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] span,
    h1, h2, h3, h4, h5, h6, label, .stCaption, [data-testid="stCaptionContainer"] {{
        color: {T['text']} !important;
    }}
    [data-testid="stCaptionContainer"], .stCaption, small {{
        color: {T['subtext']} !important;
    }}

    .hero {{
        padding: 1.6rem 2rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 30px rgba(99,102,241,0.25);
    }}
    .hero h1 {{ color: white !important; margin: 0; font-size: 2rem; }}
    .hero p {{ color: rgba(255,255,255,0.92) !important; margin: 0.3rem 0 0 0; font-size: 1rem; }}

    .metric-card {{
        background: {T['card_bg']};
        border: 1px solid {T['border']};
        border-radius: 14px;
        padding: 0.9rem 1rem;
        text-align: center;
    }}
    .metric-card .val {{ font-size: 1.6rem; font-weight: 700; color: {T['accent']} !important; }}
    .metric-card .lbl {{ font-size: 0.8rem; color: {T['subtext']} !important; text-transform: uppercase; letter-spacing: 0.04em; }}

    /* --- Sidebar: give it an explicit background so custom text colors actually contrast --- */
    section[data-testid="stSidebar"] {{
        background-color: {T['sidebar_bg']} !important;
        border-right: 1px solid {T['border']};
    }}
    section[data-testid="stSidebar"] * {{
        color: {T['text']} !important;
        opacity: 1 !important;
    }}

    /* Widget labels (e.g. "Model", "Upload one or more PDFs") */
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {{
        color: {T['text']} !important;
    }}

    /* Radio / checkbox option text ("Dark", "Light") */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label span,
    section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] * {{
        color: {T['text']} !important;
    }}

    /* Dropdown / select box */
    section[data-testid="stSidebar"] [data-baseweb="select"] * ,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * ,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] * {{
        color: {T['text']} !important;
        opacity: 1 !important;
    }}
    section[data-testid="stSidebar"] [data-baseweb="select"] > div ,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
        background-color: {T['input_bg']} !important;
        border: 1px solid {T['border']} !important;
    }}

    /* Expander headers ("Advanced settings", "Use a different key instead") */
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary * {{
        color: {T['text']} !important;
    }}

    /* --- Secondary buttons (Clear chat, Reset all, Use a different key) ---
       Background was never pinned before, so white text sat on Streamlit's
       default white button bg and only appeared during the brief hover-tint. */
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{
        background-color: {T['input_bg']} !important;
        border: 1px solid {T['border']} !important;
        color: {T['text']} !important;
    }}
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] p,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] span,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] div {{
        color: {T['text']} !important;
    }}
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:focus,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:active {{
        background-color: {T['input_bg']} !important;
        border-color: {T['accent']} !important;
        color: {T['text']} !important;
    }}

    /* Primary button (Process documents) — keep label white in both themes */
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] span,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] div {{
        color: white !important;
    }}

    .source-chip {{
        display: inline-block;
        background: {T['chip_bg']};
        color: {T['chip_text']} !important;
        border: 1px solid {T['chip_border']};
        border-radius: 999px;
        padding: 0.15rem 0.7rem;
        font-size: 0.75rem;
        margin: 0.15rem;
    }}

    div[data-testid="stChatMessage"] {{
        border-radius: 14px;
        padding: 0.4rem 0.2rem;
        background: {T['card_bg']};
    }}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------------------
defaults = {
    "chat_history": [],       # [{"role": "user"/"assistant", "content": str, "sources": [...]}]
    "insights": None,         # {"summary": str, "questions": [str]} generated after processing
    "pending_prompt": None,   # set by suggested-question / regenerate buttons
    "vectorstore": None,      # kept in session so sidebar settings apply without re-embedding
    "doc_stats": None,        # {"files": int, "pages": int, "chunks": int, "names": [...]}
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    theme_choice = st.radio("🎨 Theme", ["Dark", "Light"],
                             index=0 if st.session_state.theme == "Dark" else 1, horizontal=True)
    if theme_choice != st.session_state.theme:
        st.session_state.theme = theme_choice
        st.rerun()

    st.header("⚙️ Setup")

    env_key = os.getenv("GROQ_API_KEY", "")
    if env_key:
        st.success("Groq API key loaded from server (.env). ✅")
        with st.expander("Use a different key instead"):
            override_key = st.text_input("Your own Groq API key", type="password",
                                          help="Overrides the server key for this session only.")
        groq_api_key = override_key or env_key
    else:
        groq_api_key = st.text_input(
            "Groq API key",
            type="password",
            help="Not set on the server. Paste your own — get a free key at console.groq.com. "
                 "It's only kept in your browser session, never written to disk.",
        )

    model_label = st.selectbox("Model", list(MODEL_OPTIONS.keys()), index=0)
    model_name = MODEL_OPTIONS[model_label]

    with st.expander("🔧 Advanced settings"):
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
        top_k = st.slider("Chunks retrieved per question (k)", 2, 10, 4, 1)
        chunk_size = st.slider("Chunk size", 500, 2000, 1000, 100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, 50)

    st.divider()
    st.header("📄 Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    process_clicked = st.button("🚀 Process documents", type="primary", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        elif not groq_api_key:
            st.error("A Groq API key is required. Add it above or set GROQ_API_KEY in .env.")
        else:
            progress = st.progress(0, text="Starting...")
            try:
                all_splits = []
                total_pages = 0
                names = []
                n = len(uploaded_files)
                for i, f in enumerate(uploaded_files):
                    progress.progress((i) / n, text=f"Reading {f.name}...")
                    splits, num_pages = process_and_split_pdf(
                        f.getvalue(), chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                        display_name=f.name,
                    )
                    all_splits.extend(splits)
                    total_pages += num_pages
                    names.append(f.name)

                progress.progress(0.7, text="Building vector index...")
                vectorstore = create_vectorstore(all_splits)

                st.session_state.vectorstore = vectorstore

                progress.progress(0.85, text="Writing summary & suggested questions...")
                st.session_state.insights = generate_doc_insights(all_splits, groq_api_key, model_name)
                st.session_state.doc_stats = {
                    "files": len(uploaded_files),
                    "pages": total_pages,
                    "chunks": len(all_splits),
                    "names": names,
                }
                st.session_state.chat_history = []
                progress.progress(1.0, text="Done!")
                st.success(f"Processed {len(uploaded_files)} file(s) successfully!")
            except Exception as e:
                st.error(f"Error processing documents: {e}")
            finally:
                progress.empty()

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🧹 Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    with col_b:
        if st.button("♻️ Reset all", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.vectorstore = None
            st.session_state.insights = None
            st.session_state.doc_stats = None
            st.rerun()

    if st.session_state.chat_history:
        transcript = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in st.session_state.chat_history
        )
        st.download_button(
            "⬇️ Download chat",
            data=transcript,
            file_name=f"rag_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            use_container_width=True,
        )

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🤖 RAG Question-Answering Bot</h1>
    <p>Upload PDFs, then ask questions and get grounded answers with cited sources.</p>
</div>
""", unsafe_allow_html=True)

stats = st.session_state.doc_stats
c1, c2, c3, c4 = st.columns(4)
for col, val, lbl in [
    (c1, stats["files"] if stats else 0, "Documents"),
    (c2, stats["pages"] if stats else 0, "Pages"),
    (c3, stats["chunks"] if stats else 0, "Chunks indexed"),
    (c4, len(st.session_state.chat_history), "Messages"),
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>',
                     unsafe_allow_html=True)

st.write("")

# --------------------------------------------------------------------------------------
# Main chat
# --------------------------------------------------------------------------------------
def render_sources(sources):
    if sources:
        with st.expander(f"🔎 {len(sources)} source excerpt(s)"):
            for s_ in sources:
                st.markdown(f'<span class="source-chip">{s_["label"]}</span>', unsafe_allow_html=True)
                st.caption(s_["snippet"])


def render_feedback(msg):
    """👍/👎 under an assistant answer; the rating is saved to the analytics DB."""
    if not hasattr(st, "feedback") or not msg.get("id"):
        return
    rating = st.feedback("thumbs", key=f"fb_{msg['id']}")  # 1 = up, 0 = down
    if rating is not None and rating != msg.get("feedback"):
        msg["feedback"] = rating
        try:
            set_feedback(msg["id"], rating)
        except Exception:
            pass  # analytics must never break the chat


if st.session_state.vectorstore is None:
    st.info("👈 Upload one or more PDFs in the sidebar and click **Process documents** to start chatting.")
else:
    if stats:
        with st.expander(f"📚 Indexed documents ({stats['files']})"):
            for name in stats["names"]:
                st.markdown(f'<span class="source-chip">{name}</span>', unsafe_allow_html=True)

    insights = st.session_state.insights or {}
    if insights.get("summary"):
        with st.expander("📝 Document summary"):
            st.markdown(insights["summary"])

    history = st.session_state.chat_history
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources"))
                render_feedback(msg)

    # 🔄 Regenerate the last answer
    if len(history) >= 2 and history[-1]["role"] == "assistant":
        if st.button("🔄 Regenerate answer"):
            st.session_state.pending_prompt = history[-2]["content"]
            del history[-2:]
            st.rerun()

    # 💡 Suggested starter questions (only on an empty chat)
    if not history and insights.get("questions"):
        st.markdown("**💡 Try asking:**")
        for j, q in enumerate(insights["questions"]):
            if st.button(q, key=f"sugg_{j}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()

    pending = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    prompt = st.chat_input("Ask a question about your document(s)...") or pending

    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Build LangChain message objects from prior turns (trimmed to save free-tier tokens)
        lc_history = []
        for m in trim_history(st.session_state.chat_history[:-1], max_messages=6):
            cls = HumanMessage if m["role"] == "user" else AIMessage
            lc_history.append(cls(content=m["content"]))

        answered = False
        with st.chat_message("assistant"):
            try:
                if not groq_api_key:
                    raise ValueError("A Groq API key is required. Add it in the sidebar or .env.")
                # Cheap to build (no model loading), so sidebar changes to model / temperature /
                # k take effect immediately without re-processing the PDFs.
                chain = build_rag_chain(
                    st.session_state.vectorstore, groq_api_key, model_name=model_name,
                    temperature=temperature, k=top_k,
                )
                holder = {"context": []}

                def answer_stream():
                    for chunk in chain.stream({"input": prompt, "chat_history": lc_history}):
                        if "context" in chunk:
                            holder["context"] = chunk["context"]
                        if chunk.get("answer"):
                            yield chunk["answer"]

                t0 = time.perf_counter()
                answer = st.write_stream(answer_stream())
                latency_ms = int((time.perf_counter() - t0) * 1000)
                sources = format_sources(holder["context"])

                try:
                    interaction_id = log_interaction(prompt, answer, model_name, latency_ms, len(sources))
                except Exception:
                    interaction_id = None  # analytics must never break the chat

                st.session_state.chat_history.append({
                    "role": "assistant", "content": answer, "sources": sources, "id": interaction_id,
                })
                answered = True
            except Exception as e:
                st.error(friendly_error(e))

        if answered:
            st.rerun()  # re-draw from history so 👍/👎 and 🔄 appear on the new answer