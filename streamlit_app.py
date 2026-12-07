import os
import time
import streamlit as st

# Load Streamlit Cloud Secrets into environment variables for LangChain & Groq
for secret_key in ("GROQ_API_KEY", "LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2", "LANGCHAIN_PROJECT"):
    if secret_key in st.secrets and not os.getenv(secret_key):
        os.environ[secret_key] = str(st.secrets[secret_key])

from app.graph import copilot_app

st.set_page_config(page_title="E-Commerce LangGraph Copilot", page_icon="🛒", layout="centered")
st.title("🛒 Autonomous E-Commerce Catalog & Support Copilot")
st.caption("LangGraph (Router → Filter Extractor → Hybrid FAISS + BM25 → Self-Reflection Grader) + Groq")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

cols = st.columns(2)
samples = [
    "Best 5G phone under 20000 with OIS camera and fast charging",
    "Compare OnePlus Nord CE 4 and Samsung Galaxy A55",
    "Can I return an opened smartphone if I don't like the color?",
    "Write a Python binary search function",
]
picked = None
for i, s in enumerate(samples):
    if cols[i % 2].button(s, use_container_width=True):
        picked = s

prompt = st.chat_input("Ask about smartphones, comparisons, or store return/warranty policies...") or picked

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running LangGraph workflow..."):
            start = time.perf_counter()
            result = copilot_app.invoke({"user_query": prompt})
            latency_ms = (time.perf_counter() - start) * 1000

            answer = result.get("final_answer", "No response generated.")
            intent = result.get("intent", "unknown")
            filters = {
                k: v for k, v in result.get("filters", {}).items()
                if v is not None and k not in ("semantic_query", "category")
            }
            citations = ", ".join(result.get("citations", [])) or "None"
            retries = result.get("retry_count", 0)

            reply = (
                f"{answer}\n\n---\n"
                f"**Agent Trace:** `Intent: {intent}` | `Filters: {filters or 'None'}` | "
                f"`Citations: {citations}` | `Retries: {retries}` | `Latency: {latency_ms:.0f} ms`"
            )
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
