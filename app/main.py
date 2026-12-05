import gradio as gr
from fastapi import FastAPI, HTTPException
from app.schemas import ChatRequest, ChatResponse
from app.graph import copilot_app
from app.ui import create_gradio_app

app = FastAPI(
    title="Agentic E-Commerce Catalog & Support Copilot",
    description="LangGraph + Hybrid FAISS/BM25 RAG microservice for product discovery and policy Q&A.",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "ecommerce-langgraph-copilot"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    try:
        result = copilot_app.invoke({"user_query": request.query})
        return ChatResponse(
            answer=result["final_answer"],
            intent=result["intent"],
            applied_filters=result.get("filters", {}),
            citations=result.get("citations", []),
            retries_used=result.get("retry_count", 0),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


gradio_ui = create_gradio_app()
app = gr.mount_gradio_app(app, gradio_ui, path="/")
