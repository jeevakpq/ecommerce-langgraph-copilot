import os
import time
import streamlit as st

# Load secrets from Streamlit secrets into environment variables
for secret_key in ("GROQ_API_KEY", "LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2", "LANGCHAIN_PROJECT"):
    if secret_key in st.secrets and not os.getenv(secret_key):
        os.environ[secret_key] = str(st.secrets[secret_key])

from app.graph import copilot_app, retriever

st.set_page_config(
    page_title="Autonomous E-Commerce Copilot | LangGraph + Hybrid RAG",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for container width, badges, and button styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 3.75rem; padding-bottom: 2rem; max-width: 960px; }
    .hero-badge {
        display: inline-block; padding: 0.25rem 0.65rem; margin: 0 0.4rem 0.5rem 0;
        border-radius: 999px; font-size: 0.78rem; font-weight: 600;
        background-color: rgba(59, 130, 246, 0.14); color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .stButton > button { border-radius: 10px; text-align: left; font-size: 0.86rem; padding: 0.55rem 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- SIDEBAR: Catalog Stats & LangGraph Architecture ---
with st.sidebar:
    st.markdown("## 🛒 E-Commerce Copilot")
    st.caption("Agentic Product Discovery & Policy Q&A")

    product_df = retriever.df[retriever.df["category"] == "product"]
    policy_count = int((retriever.df["category"] == "policy").sum())
    brands = sorted(product_df["brand"].dropna().unique().tolist())

    c1, c2 = st.columns(2)
    c1.metric("Active SKUs", f"{len(product_df)}")
    c2.metric("Store Policies", f"{policy_count}")

    st.markdown(f"**Price Range:** ₹{int(product_df['price'].min()):,} – ₹{int(product_df['price'].max()):,}  \n**Brands ({len(brands)}):** {', '.join(brands)}")
    st.divider()
    st.markdown("### 🏗️ LangGraph Pipeline\n1. **Intent Router**  \n2. **Metadata Extractor**  \n3. **Hybrid Search**  \n4. **Self-Reflection Grader**  \n5. **Grounded Synthesizer**")
    st.divider()
    st.markdown("**Links:**  \n• [GitHub Source Code](https://github.com)  \n• Built by **KP Jeevanandam**")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN HEADER ---
st.markdown(
    """
    <div>
        <span class="hero-badge">LangGraph Stateful Agent</span>
        <span class="hero-badge">Hybrid FAISS + BM25 RAG</span>
        <span class="hero-badge">Groq Inference</span>
        <span class="hero-badge">LangSmith Traced</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.title("Autonomous E-Commerce Catalog & Support Copilot")
st.caption("Ask natural-language shopping questions, compare smartphones side-by-side, or verify store policies.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display message history with expandable telemetry trace
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])
        if msg.get("trace"):
            t = msg["trace"]
            with st.expander(f"🔍 Agent Execution Trace — Intent: `{t['intent']}` | Citations: `{t['citations']}` | `{t['latency_ms']:.0f} ms`", expanded=False):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Intent", t["intent"])
                m2.metric("Self-Retries", t["retries"])
                m3.metric("Latency", f"{t['latency_ms']:.0f} ms")
                m4.metric("Cited Docs", t["doc_count"])
                st.json({"extracted_filters": t["filters"], "citations": t["citations_list"]})

# Sample prompt buttons when chat is empty
picked = None
if not st.session_state.messages:
    st.markdown("#### 💡 Try a Sample Query")
    samples = [
        "📱 Best 5G phone under ₹20,000 with OIS camera and fast charging",
        "⚖️ Compare iPhone 16 Pro and Samsung Galaxy S24 Ultra",
        "💎 Show the highest priced flagship smartphones available",
        "📦 What is your Open-Box Delivery and return policy for opened phones?",
    ]
    cols = st.columns(2)
    for idx, sample_text in enumerate(samples):
        if cols[idx % 2].button(sample_text, use_container_width=True, key=f"sample_{idx}"):
            picked = sample_text.split(" ", 1)[1]

prompt = st.chat_input("Ask about smartphones, specs, comparisons, or store policies...") or picked

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        with st.status("Running LangGraph nodes...", expanded=False) as status:
            start = time.perf_counter()
            result = copilot_app.invoke({"user_query": prompt})
            latency_ms = (time.perf_counter() - start) * 1000
            status.update(label=f"Completed in {latency_ms:.0f} ms", state="complete", expanded=False)

        answer = result.get("final_answer", "No response generated.")
        intent = result.get("intent", "unknown")
        raw_filters = result.get("filters", {})
        clean_filters = {k: v for k, v in raw_filters.items() if v is not None and k not in ("semantic_query", "category")}
        citations_list = result.get("citations", [])
        citations_str = ", ".join(citations_list) if citations_list else "None"
        retries = result.get("retry_count", 0)

        st.markdown(answer)

        trace_data = {
            "intent": intent,
            "filters": clean_filters or {"none": "unconstrained"},
            "citations": citations_str,
            "citations_list": citations_list,
            "doc_count": len(citations_list),
            "retries": retries,
            "latency_ms": latency_ms,
        }

        with st.expander(f"🔍 Agent Execution Trace — Intent: `{intent}` | Citations: `{citations_str}` | `{latency_ms:.0f} ms`", expanded=False):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Intent", intent)
            m2.metric("Self-Retries", retries)
            m3.metric("Latency", f"{latency_ms:.0f} ms")
            m4.metric("Cited Docs", len(citations_list))
            st.json({"extracted_filters": trace_data["filters"], "citations": citations_list})

        st.session_state.messages.append({"role": "assistant", "content": answer, "trace": trace_data})
        st.rerun()
