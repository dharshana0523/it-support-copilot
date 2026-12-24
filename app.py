import os
import streamlit as st
from dotenv import load_dotenv
import rag

load_dotenv()
st.set_page_config(page_title="IT Support Copilot", page_icon="🛠️")
try:
    for k in ("GEMINI_API_KEY", "ADMIN_PASSWORD"):
        if k in st.secrets:
            os.environ[k] = st.secrets[k]
except FileNotFoundError:
    pass

st.title("Enterprise IT Support Agentic RAG Copilot")
if not os.getenv("GEMINI_API_KEY"):
    st.error("Set GEMINI_API_KEY in .env or Streamlit secrets.")
    st.stop()

@st.cache_resource
def setup():
    if rag.collection().count() == 0 and os.path.isdir("docs"):
        for f in os.listdir("docs"):
            with open(os.path.join("docs", f), "rb") as fh:
                rag.add_document(f, fh.read())
    return rag.build()

graph = setup()

with st.sidebar:
    st.header("Knowledge base (admin)")
    pw = st.text_input("Admin password", type="password")
    if pw and pw == os.getenv("ADMIN_PASSWORD"):
        files = st.file_uploader("Add documents", type=["pdf", "docx", "txt", "md"],
                                 accept_multiple_files=True)
        if st.button("Index documents") and files:
            for f in files:
                st.success(f"{f.name}: {rag.add_document(f.name, f.getvalue())} chunks")
    st.caption(f"{rag.collection().count()} chunks indexed")

st.session_state.setdefault("chat", [])
for role, text in st.session_state.chat:
    st.chat_message(role).markdown(text)

if q := st.chat_input("Ask an IT question"):
    st.chat_message("user").markdown(q)
    try:
        with st.spinner("Working..."):
            r = graph.invoke({"question": q})
        out = f"{r['answer']}\n\n**Answered from:** {r['origin']}"
        if r.get("sources"):
            out += "\n\n**Sources:** " + ", ".join(r["sources"])
    except Exception as e:
        out = f"Request failed (free-tier limit or network). Details: {e}"
    st.chat_message("assistant").markdown(out)
    st.session_state.chat += [("user", q), ("assistant", out)]
