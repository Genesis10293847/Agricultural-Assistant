import html
import re
from pathlib import Path

import streamlit as st

from main import (MD_DIR, build_vocabulary, correct_query, get_index, get_retriever,
                  is_follow_up, load_passages, md_files, normalize_query_language,
                  query_language_response, query_restriction_response, query_topic_response,
                  source_label)

KB_FILE = "merged_knowledge_base.md"

st.set_page_config(page_title="Agri Assistant", page_icon="🌾", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
  [data-testid="stDeployButton"], .stDeployButton { display: none !important; }
  .user-row { display:flex; justify-content:flex-end; margin:.6rem 0; }
  .bubble-user { background:#2f6b2a; color:#fff; padding:.65rem 1rem; max-width:75%;
    border-radius:18px 18px 4px 18px; white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.45; }
  .hero { background:#f0f7e8; border:1px solid #e1e5ea; border-radius:8px; padding:1rem 1.2rem; margin-bottom:1rem; }
  .hero h3 { margin:0 0 .4rem; color:#2f6b2a; }
  .hero p { margin:0; color:#4b5563; font-size:.9rem; }
  .badge { display:inline-block; background:#e8f1e6; color:#2f6b2a; padding:2px 8px;
    border-radius:12px; font-size:.75rem; margin-top:.5rem; }
</style>
""", unsafe_allow_html=True)

FILES = None
if KB_FILE:
    kb_path = Path(MD_DIR) / KB_FILE
    if not kb_path.is_file():
        st.error(f"Knowledge base file not found: {kb_path}. Put it there or change KB_FILE in app.py.")
        st.stop()
    FILES = (str(kb_path),)
elif not md_files(MD_DIR):
    st.error(f"No .md files found in ./{MD_DIR}.")
    st.stop()


@st.cache_resource(show_spinner="Reading the knowledge base...")
def load_index(files):
    chunks = get_index(MD_DIR, files)
    return get_retriever(chunks), build_vocabulary(chunks), load_passages(chunks)


retriever, vocabulary, passages = load_index(FILES)


def user_bubble(text):
    st.markdown(
        f'<div class="user-row"><div class="bubble-user">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def split_passage(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip())]
    heading = topic = ""
    if paras and paras[0].startswith("#"):
        heading = re.sub(r"^#+\s*", "", paras.pop(0)).strip("* ")
    if paras and re.fullmatch(r"\*\*[^*\n]{3,120}\*\*", paras[0]):
        topic = paras.pop(0).strip("*")
    body = "\n\n".join(paras)
    return heading, topic, body or text


STEP_HEADING = re.compile(r"\bsteps?\b", re.I)


def is_procedure(heading, topic):
    return bool(STEP_HEADING.search(f"{heading} {topic}"))


def make_result(title, text, source, chunk):
    return {"label": title, "text": text, "source": source, "chunk": chunk}


def next_message(source, chunk):
    nxt = passages.get((source, chunk + 1))
    if not nxt:
        return None
    return {"role": "assistant", "note": None,
            "results": [make_result(nxt["title"], nxt["text"], nxt["source"], nxt["chunk"])]}


def show_next(source, chunk):
    msg = next_message(source, chunk)
    if msg:
        st.session_state.messages.append(msg)


def render_results(results, note=None, key="", allow_next=False, response=None):
    if response:
        st.write(response)
        return
    if note:
        st.caption(f"Showing results for: {note}")
    if not results:
        st.write("I couldn't find anything relevant in the knowledge base.")
        return
    shown_passages = {(r["source"], r["chunk"]) for r in results}
    for r in results:
        heading, topic, body = split_passage(r["text"])
        with st.container(border=True):
            st.markdown(body)
            source = [f"📄 **{r['label']}**"] + [x for x in (heading, topic) if x]
            st.caption("  \n".join(source))
        if (allow_next and is_procedure(heading, topic)
                and (r["source"], r["chunk"] + 1) in passages
                and (r["source"], r["chunk"] + 1) not in shown_passages):
            st.button("Next passage ➜", key=f"next_{key}_{r['chunk']}", on_click=show_next,
                      args=(r["source"], r["chunk"]))


st.session_state.setdefault("messages", [])
with st.sidebar:
    st.markdown("### 🌾 Agri Assistant")
    top_k = 1
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"{len(passages)} passages")
    st.caption("Files: " + ", ".join(p.name for p in md_files(MD_DIR, FILES)))

st.markdown(
    '<div class="hero"><h3>🌾 Agri Assistant</h3>'
    "<p>Ask questions about agriculture in the Cordillera Region.</p>"
    '<span class="badge">Local · Keyword search · Retrieval only</span></div>',
    unsafe_allow_html=True,
)

prompt = st.chat_input("Ask a question, e.g. how do I make compost?")

if prompt:
    last = next((m["results"][-1] for m in reversed(st.session_state.messages)
                 if m["role"] == "assistant" and m.get("results")), None)
    st.session_state.messages.append({"role": "user", "content": prompt})
    language_error = query_language_response(prompt)
    refusal = None if language_error else query_restriction_response(prompt)
    topic_error = None if (language_error or refusal) else query_topic_response(prompt)
    response = language_error or refusal or topic_error
    msg = {"role": "assistant", "response": response, "results": []} if response else None
    if msg is None:
        msg = next_message(last["source"], last["chunk"]) if (last and is_follow_up(prompt)) else None
    if msg is None:
        normalized = normalize_query_language(prompt)
        fixed = correct_query(normalized, vocabulary)
        docs = retriever.invoke(fixed, top_k)
        msg = {"role": "assistant",
               "note": fixed if fixed != normalized else None,
               "results": [make_result(source_label(d), d.page_content, d.metadata.get("source"),
                                       d.metadata.get("chunk", -1)) for d in docs]}
    st.session_state.messages.append(msg)
    st.rerun()

last_index = len(st.session_state.messages) - 1
for i, m in enumerate(st.session_state.messages):
    if m["role"] == "user":
        user_bubble(m["content"])
    else:
        with st.chat_message("assistant", avatar="🌾"):
            render_results(m["results"], m.get("note"), key=str(i),
                           allow_next=(i == last_index), response=m.get("response"))
