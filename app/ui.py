import time
import gradio as gr
from app.graph import copilot_app

SAMPLE_PROMPTS = [
    ["Best 5G phone under 20000 with OIS camera and fast charging"],
    ["Compare OnePlus Nord CE 4 and Samsung Galaxy A55"],
    ["Can I return an opened smartphone if I don't like the color?"],
    ["Write a Python binary search function"],
]


def respond(message: str, history: list):
    if not message or not message.strip():
        return "", history

    start = time.perf_counter()
    try:
        result = copilot_app.invoke({"user_query": message.strip()})
        latency_ms = (time.perf_counter() - start) * 1000

        answer = result.get("final_answer", "No response generated.")
        intent = result.get("intent", "unknown")
        filters = result.get("filters", {})
        citations = result.get("citations", [])
        retries = result.get("retry_count", 0)

        # Clean empty filter fields for crisp display
        active_filters = {
            k: v for k, v in filters.items()
            if v is not None and k not in ("semantic_query", "category")
        }

        trace_footer = (
            f"\n\n---\n"
            f"**Agent Trace:** `Intent: {intent}` | "
            f"`Filters: {active_filters or 'None'}` | "
            f"`Citations: {', '.join(citations) if citations else 'None'}` | "
            f"`Retries: {retries}` | "
            f"`Latency: {latency_ms:.0f} ms`"
        )
        full_reply = answer + trace_footer
    except Exception as exc:
        full_reply = f"Error running LangGraph workflow: {exc}"

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": full_reply},
    ]
    return "", history


def create_gradio_app() -> gr.Blocks:
    with gr.Blocks(title="E-Commerce LangGraph & Hybrid RAG Copilot") as demo:
        gr.Markdown(
            "# Autonomous E-Commerce Catalog & Support Copilot\n"
            "Powered by **LangGraph** (Router → Filter Extractor → Hybrid FAISS + BM25 → Self-Reflection Grader) & **FastAPI**. "
            "API docs available at [`/docs`](/docs)."
        )

        chatbot = gr.Chatbot(
            height=430,
            type="messages",
            placeholder="Ask about smartphones (budget, specs, comparisons) or store return/warranty policies...",
        )

        with gr.Row():
            msg = gr.Textbox(
                placeholder="e.g., Suggest a 5G phone under ₹20,000 with good camera and fast charging...",
                show_label=False,
                scale=5,
            )
            submit_btn = gr.Button("Send", variant="primary", scale=1)
            clear_btn = gr.Button("Clear", scale=1)

        gr.Examples(
            examples=SAMPLE_PROMPTS,
            inputs=msg,
            label="Try Sample Queries (Product Discovery, Comparison, Policy Q&A & Guardrail)",
        )

        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        submit_btn.click(respond, [msg, chatbot], [msg, chatbot])
        clear_btn.click(lambda: ("", []), outputs=[msg, chatbot])

    return demo
