"""Agri Assistant: web interface (no vectors, no embeddings).

Run (venv active, Ollama running for the generated-answer mode):
    streamlit run main.py

Knowledge comes only from corpus.md (+ glossary.json) via knowledge.py.
"""
import html

import streamlit as st
import streamlit.components.v1 as components

import knowledge

st.set_page_config(
    page_title="Agri Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------- settings
DEFAULT_MODELS = ["llama3.2", "llama3.1:8b"]

# ---------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap');
:root{
  color-scheme: light;
  --green:#3d8b3d; --green-text:#2f6b2a; --green-soft:#e8f1e6;
  --blue:#2563eb; --link:#2563eb; --blue-soft:#eaf0ff;
  --ink:#1f2933; --gray:#4b5563; --muted:#6b7280; --panel:#f6f8fa; --line:#e1e5ea;
}
html, body, .stApp, [class*="css"]{ font-family: Roboto, Arial, Helvetica, sans-serif; color:var(--ink); }
.stApp { background: var(--background-color); }
[data-testid="stChatMessage"] { background: var(--secondary-background-color); }   
footer, [data-testid="stDeployButton"]{ display:none !important; }
[data-testid="stHeader"]{ background:#ffffff; border-bottom:1px solid var(--line); }
.block-container{ padding-top:0.5rem; padding-bottom:2rem; max-width:none; }
a{ color:var(--link); }
.sticky-intro{
  position:sticky; top:0; z-index:20; background:#fff;
  width:100vw; max-width:none; margin-left:calc(100% - 100vw + 5rem);
}
@media (max-width: 640px){
  .sticky-intro{ margin-left:calc(100% - 100vw + 1rem); }
}
body:has([data-testid="stSidebar"][data-collapsed="false"]) .sticky-intro{
  width:100%; margin-left:0;
}

/* keep everything readable even if Streamlit is running in dark mode */
.stApp :is(p, li, label, h1, h2, h3, h4, h5, h6, summary, small, [data-testid="stCaptionContainer"]){ color:var(--ink); }
[data-testid="stSidebar"] :is(p, label, span, div){ color:var(--ink); }
[data-testid="stChatInput"]{ background:transparent; }
[data-testid="stChatInput"] > div{ background:#fff; border:1px solid #cbd5e1; border-radius:24px; }
[data-testid="stChatInput"] textarea{ color:var(--ink); background:#fff; caret-color:var(--ink); }
[data-testid="stChatInput"] textarea::placeholder{ color:var(--muted); }
[data-baseweb="select"] > div{ background:#fff; border-color:#cbd5e1; }
[data-baseweb="select"] :is(div, span, input){ color:var(--ink); }
[data-baseweb="popover"] :is(ul, li){ background:#fff; color:var(--ink); }
[data-testid="stExpander"] details{ background:#fff; border:1px solid var(--line); border-radius:8px; }
[data-testid="stExpander"] summary{ color:var(--ink); }

/* utility strip */
.utility{ background:var(--green-soft); color:var(--green-text); font-size:.78rem; padding:.4rem 1rem;
  display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; }

/* masthead */
.masthead{ position:relative; overflow:hidden; background:linear-gradient(135deg,#55a34e,#3a8a3a); color:#fff; }
.masthead::after{ content:""; position:absolute; left:0; right:0; bottom:0; height:70%;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 120' preserveAspectRatio='none'><polygon fill='white' fill-opacity='0.14' points='0,120 0,78 140,38 250,84 400,18 560,90 700,34 880,96 1020,44 1200,88 1200,120'/><polygon fill='white' fill-opacity='0.10' points='0,120 0,98 180,62 330,100 520,56 760,104 960,70 1200,102 1200,120'/></svg>");
  background-size:100% 100%; background-repeat:no-repeat; pointer-events:none; }
.mast-inner{ position:relative; z-index:1; display:flex; align-items:center; gap:1.1rem; padding:1.6rem 1.25rem 1.9rem; }
.mark{ width:64px; height:64px; border-radius:50%; background:#fff; display:flex; align-items:center;
  justify-content:center; font-size:2rem; flex:0 0 auto; box-shadow:0 2px 6px rgba(0,0,0,.15); }
.mast-kicker{ text-transform:uppercase; letter-spacing:.12em; font-size:.75rem; opacity:.95; }
.mast-title{ font-size:2rem; font-weight:700; line-height:1.15; }
.mast-sub{ font-size:.95rem; opacity:.97; margin-top:.2rem; max-width:44rem; }

.crumbs{ 
    font-size:.82rem;
    color:var(--muted); 
    margin:.9rem 0 .8rem; 
    padding: 1 rem 1.25rem;
    

}

/* sidebar */
[data-testid="stSidebar"]{ background:var(--panel); border-right:1px solid var(--line); }

/* widget cards */
.wtitle{ background:var(--green); color:#fff !important; padding:.45rem .8rem; font-weight:700; font-size:.88rem;
  letter-spacing:.02em; margin:.2rem 0 .6rem; border-radius:3px; }
.callout{ background:var(--panel); border-left:4px solid var(--green); padding:.9rem 1.05rem; border-radius:3px; margin-bottom:1rem; }
.callout h4{ margin:0 0 .35rem; color:var(--green-text); font-size:1.02rem; }
.callout p, .callout li{ color:var(--gray); font-size:.92rem; margin:.2rem 0; }

/* chat bubbles: you on the right, the assistant on the left */
.user-row{ display:flex; justify-content:flex-end; margin:.6rem 0; }
.bubble-user{ background:var(--blue); color:#fff; padding:.65rem 1rem; max-width:75%;
  border-radius:18px 18px 4px 18px; white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.45; }
[data-testid="stChatMessage"]{ background:var(--panel); border:1px solid var(--line);
  border-radius:18px 18px 18px 4px; max-width:88%; padding:.7rem 1rem; }
[data-testid="stChatMessage"] :is(p, li, span, div, summary, strong, em, code, td, th, h1, h2, h3, h4){ color:var(--ink); }
.bot-thinking{ min-height:1.7rem; font-size:1.25rem; line-height:1.4; }
.bot-thinking::before{ content:"🌾"; animation:wheat-cycle 1.2s steps(1,end) infinite; }
@keyframes wheat-cycle{
  0%, 32%{ content:"🌾"; }
  33%, 65%{ content:"🌾🌾"; }
  66%, 99%{ content:"🌾🌾🌾"; }
  100%{ content:"🌾"; }
}
@media (prefers-reduced-motion: reduce){
  .bot-thinking::before{ animation:none; content:"🌾"; }
}

/* buttons */
div.stButton > button{ width:100%; background:#fff; color:var(--link); border:1px solid #cbd5e1;
  border-radius:4px; justify-content:flex-start; text-align:left; }
div.stButton > button:hover{ background:var(--link); color:#fff; border-color:var(--link); }
div.stButton > button p{ color:var(--link); }
div.stButton > button:hover p{ color:#fff !important; }

/* footer */
.site-footer{ background:var(--panel); color:var(--gray); border-top:1px solid var(--line);
  padding:1rem 1.25rem; margin-top:2rem; font-size:.84rem; line-height:1.5; }
.site-footer strong{ color:var(--ink); }
</style>
"""

HEADER = """
<div class="utility"><span>A student project inspired by the DA-CAR website</span>
<span>Answers come only from the loaded documents. Runs locally.</span></div>
<div class="masthead"><div class="mast-inner">
  <div class="mark">🌾</div>
  <div>
    <div class="mast-title">Agri Assistant</div>
  </div>
</div></div>
"""

FOOTER = """

"""
# <div class="site-footer">
# <strong>Agri Assistant</strong> is an academic project and is not an official service of the Department of Agriculture.
# Answers are generated by a small local language model from the documents loaded into it and can be incomplete or wrong.
# Please verify important information with the original source or the relevant office.
# </div>

st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- backend
def _mtime(path):
    return path.stat().st_mtime if path.exists() else 0


@st.cache_resource(show_spinner="Loading the knowledge base...")
def load_kb(corpus_mtime, glossary_mtime):
    # the mtimes are only cache keys: editing corpus.md or glossary.json reloads it
    return knowledge.KnowledgeBase()


try:
    kb = load_kb(_mtime(knowledge.CORPUS_PATH), _mtime(knowledge.GLOSSARY_PATH))
except Exception as e:
    st.error(f"Could not load the knowledge base: {e}")
    st.stop()


@st.cache_data(ttl=30, show_spinner=False)
def installed_models():
    try:
        import ollama
        names = [m.model for m in ollama.list().models]
        names = [n for n in names if "embed" not in n]
        return names or DEFAULT_MODELS
    except Exception:
        return DEFAULT_MODELS


def user_bubble(text):
    """Right-aligned chat bubble for the person's own message (text is escaped)."""
    st.markdown(
        f'<div class="user-row"><div class="bubble-user">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources, excerpts):
    for s in sources:
        st.caption(f"📄 {s['label']}")
        for q in s.get("quotes", []):
            st.markdown(f"> {q}")
        if excerpts:
            st.text(s["text"][:600])


def render_result(res, excerpts):
    """Draws one assistant reply and returns the dict to store in the chat history."""
    status = res["status"]
    if status == "answer":
        st.markdown(res["answer"])
        if res.get("kind") == "glossary":
            st.caption("📖 From the project glossary. The passages below use the related words.")
        else:
            st.caption("✅ Quotes and numbers verified against the sources" if res.get("verified")
                       else "⚠️ Not verified against the sources")
        sources, content = res["sources"], res["answer"]
    elif status == "passages":
        st.markdown("Here are the most relevant passages from the documents:")
        for s in res["results"]:
            st.markdown(f"**{s['label']}**")
            st.markdown(s["text"])
        if res.get("hint"):
            st.info(res["hint"])
        sources, content = [], "Here are the most relevant passages from the documents."
    else:  # refused / error
        st.markdown(res["message"])
        sources, content = res.get("results") or res.get("related") or [], res["message"]
    if res.get("understood") and status in ("answer", "passages"):
        st.caption("🔎 Searched for: " + ", ".join(res["understood"]))
    if sources:
        if res.get("kind") == "glossary":
            title = "Related passages"
        elif res.get("related"):
            title = "Closest passages (they do not answer the question)"
        else:
            title = "Sources"
        with st.expander(f"{title} ({len(sources)})"):
            render_sources(sources, excerpts)
    return {"role": "assistant", "content": content, "sources": sources,
            "status": status, "verified": res.get("verified"), "raw": res}


# ---------------------------------------------------------------- state
st.session_state.setdefault("messages", [])

# ---------------------------------------------------------------- page
models = installed_models()
default_idx = models.index("llama3.2") if "llama3.2" in models else 0
with st.sidebar:
    st.markdown('<div class="wtitle">Knowledge base</div>', unsafe_allow_html=True)
    rows = kb.summary()
    st.caption(f"{len(rows)} documents · {len(kb.chunks)} searchable sections")
    with st.expander("View contents"):
        st.dataframe(rows, hide_index=True)

    st.markdown('<div class="wtitle">Answer settings</div>', unsafe_allow_html=True)
    use_llm = st.toggle(
        "Write answers with the AI model",
        value=True,
        help="Off = show the matching passages only. No model is used at all.",
    )
    model_name = st.selectbox(
        "Chat model",
        models,
        index=default_idx,
        disabled=not use_llm,
        help="Larger models such as llama3.1:8b follow the rules better but are slower.",
    )
    strict = st.toggle(
        "Require verified quotes",
        value=True,
        disabled=not use_llm,
        help="Discard any answer whose quotes or numbers are not found in the sources.",
    )
    top_k = st.slider("Passages to read", 1, 8, 3,
                      help="How many sections of the documents are used for each question.")
    min_cov = st.slider(
        "Match strictness", 0.2, 1.0, 0.5, 0.05,
        help="Share of the question's key words that must appear in a section. "
             "Higher = refuses more often.",
    )
    show_excerpts = st.toggle("Show excerpts under answers", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

prompt = st.chat_input("Ask a question about the documents...")
components.html(
    """
    <script>
    const host = window.parent;
    if (!host.__agriChatBlankClickInstalled) {
      host.__agriChatBlankClickInstalled = true;
      host.document.addEventListener("click", (event) => {
        const target = event.target;
        if (!(target instanceof host.Element)) return;
        if (!target.closest('[data-testid="stMain"]')) return;
        if (target.closest(
          'button, a, input, textarea, select, [role="button"], ' +
          '[data-testid="stChatInput"], [data-testid="stChatMessage"], ' +
          '[data-testid="stExpander"]'
        )) return;
        host.document.querySelector('[data-testid="stChatInputTextArea"]')?.focus();
      }, true);
    }
    </script>
    """,
    height=0,
    scrolling=False,
)
question = prompt
st.markdown(
    f'<div class="sticky-intro">{HEADER}</div>',
    unsafe_allow_html=True,
)

for m in st.session_state.messages:
    if m["role"] == "user":
        user_bubble(m["content"])
    else:
        with st.chat_message("assistant", avatar="🌾"):
            render_result(m["raw"], show_excerpts)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    user_bubble(question)
    with st.chat_message("assistant", avatar="🌾"):
        thinking = st.empty()
        thinking.markdown(
            '<div class="bot-thinking" role="status" aria-label="Assistant is responding"></div>',
            unsafe_allow_html=True,
        )
        res = knowledge.ask(
            kb, question, model=model_name if use_llm else None, k=top_k,
            min_coverage=min_cov, use_llm=use_llm, strict=strict,
        )
        thinking.empty()
        st.session_state.messages.append(render_result(res, show_excerpts))
        if res["status"] == "error":
            st.info("Make sure the Ollama app is running and the selected model is installed, "
                    "or switch off 'Write answers with the AI model' to see passages only.")

st.markdown(FOOTER, unsafe_allow_html=True)