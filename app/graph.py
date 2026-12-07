import os
from typing import Literal
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from app.schemas import GraphState, RouteDecision, SearchFilters, GradeDecision
from app.retriever import HybridCatalogRetriever

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
retriever = HybridCatalogRetriever()


# --- NODE 1: Intent & Guardrail Router ---
def route_query(state: GraphState) -> GraphState:
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an e-commerce query router. Classify the user request into:\n"
            "- 'product_search': finding, listing, comparing, or asking specs/brands/reviews of smartphones.\n"
            "- 'policy_inquiry': return, replacement, refund, shipping, open-box delivery, or warranty rules.\n"
            "- 'out_of_scope': unrelated topics (politics, coding help, general trivia, etc.)."
        )),
        ("human", "{query}")
    ])
    chain = prompt | llm.with_structured_output(RouteDecision)
    decision: RouteDecision = chain.invoke({"query": state["user_query"]})
    return {**state, "intent": decision.intent, "retry_count": 0}


# --- NODE 2: Metadata Filter Extractor ---
def extract_filters(state: GraphState) -> GraphState:
    if state["intent"] == "policy_inquiry":
        return {
            **state,
            "filters": {"semantic_query": state["user_query"], "category": "policy"}
        }

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Extract structured search filters from the e-commerce query. "
            "Normalize brand names (e.g., 'Redmi' -> 'Xiaomi', 'Pixel' -> 'Google', 'iPhone' -> 'Apple'). "
            "IMPORTANT: Return null (None) for max_price, min_rating, and brand if not explicitly requested. "
            "Never return 0 or empty strings."
        )),
        ("human", "{query}")
    ])
    chain = prompt | llm.with_structured_output(SearchFilters)
    parsed: SearchFilters = chain.invoke({"query": state["user_query"]})
    filters = parsed.model_dump()

    # Sanitize 0 or string 'null'/'none' values from LLMs
    if not filters.get("max_price") or filters["max_price"] <= 0:
        filters["max_price"] = None
    if not filters.get("min_rating") or filters["min_rating"] <= 0:
        filters["min_rating"] = None
    if not filters.get("brand") or str(filters["brand"]).strip().lower() in ("none", "null", "n/a", ""):
        filters["brand"] = None

    filters["category"] = "product"
    return {**state, "filters": filters}


# --- NODE 3: Hybrid Retrieval ---
def retrieve_docs(state: GraphState) -> GraphState:
    f = state["filters"]
    docs = retriever.search(
        query=f.get("semantic_query", state["user_query"]),
        category=f.get("category"),
        max_price=f.get("max_price"),
        min_rating=f.get("min_rating"),
        brand=f.get("brand"),
        sort_by=f.get("sort_by", "relevance"),
        top_k=8,
    )

    return {**state, "retrieved_docs": docs}


# --- NODE 4: Self-Reflection Relevance Grader ---
def grade_retrieval(state: GraphState) -> GraphState:
    docs = state.get("retrieved_docs", [])
    if not docs:
        new_filters = dict(state["filters"])
        new_filters["brand"] = None
        new_filters["min_rating"] = None
        return {
            **state,
            "is_relevant": False,
            "retry_count": state["retry_count"] + 1,
            "filters": new_filters,
        }

    context_preview = "\n".join([f"- {d['title']} (₹{d['price']}): {d['specs']}" for d in docs])
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Evaluate whether the retrieved catalog/policy documents are relevant enough to answer the user's question. "
            "If not relevant, provide a better keyword-focused rewritten_query."
        )),
        ("human", "User Query: {query}\n\nRetrieved:\n{context}")
    ])
    chain = prompt | llm.with_structured_output(GradeDecision)
    grade: GradeDecision = chain.invoke({"query": state["user_query"], "context": context_preview})

    updated_filters = dict(state["filters"])
    if not grade.is_relevant and grade.rewritten_query:
        updated_filters["semantic_query"] = grade.rewritten_query

    return {
        **state,
        "is_relevant": grade.is_relevant,
        "retry_count": state["retry_count"] + (0 if grade.is_relevant else 1),
        "filters": updated_filters,
    }


# --- NODE 5: Grounded Answer Generator ---
def generate_answer(state: GraphState) -> GraphState:
    docs = state.get("retrieved_docs", [])
    if not docs:
        return {
            **state,
            "final_answer": (
                "I couldn't find exact products matching all your filters in the current catalog. "
                "Try relaxing your price ceiling or brand constraint, and I can suggest the closest alternatives."
            ),
            "citations": []
        }

    product_df = retriever.df[retriever.df["category"] == "product"]
    available_brands = sorted(product_df["brand"].dropna().unique().tolist())
    total_skus = int(len(product_df))
    min_price = int(product_df["price"].min()) if total_skus > 0 else 0
    max_price = int(product_df["price"].max()) if total_skus > 0 else 0
    catalog_overview = (
        f"Catalog Overview: {total_skus} smartphones available across {len(available_brands)} brands "
        f"({', '.join(available_brands)}), priced from ₹{min_price:,} to ₹{max_price:,}."
    )

    context_blocks = []
    citations = []
    for d in docs:
        citations.append(d["sku"])
        if d["category"] == "product":
            context_blocks.append(
                f"[{d['sku']}] {d['title']} | Brand: {d['brand']} | Price: ₹{d['price']:,} | Rating: {d['rating']}/5\n"
                f"Specs: {d['specs']}\nCustomer Feedback: {d['reviews_summary']}"
            )
        else:
            context_blocks.append(f"[{d['sku']}] {d['title']}\nDetails: {d['specs']}")

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an accurate E-Commerce Catalog & Support Assistant. "
            "Answer strictly using ONLY the provided context and Catalog Overview. "
            "Cite product/policy SKUs like [SM-A55-5G] whenever referencing specific items or policies. "
            "If comparing multiple phones, include a concise Markdown comparison table. "
            "Never invent specs, brands, or prices."
        )),
        ("human", "Question: {query}\n\nVerified Context:\n{context}")
    ])
    response = (prompt | llm).invoke({
        "query": state["user_query"],
        "context": f"{catalog_overview}\n\n" + "\n\n".join(context_blocks)
    })

    return {
        **state,
        "final_answer": response.content,
        "citations": citations
    }


# --- NODE 6: Guardrail Rejection ---
def handle_out_of_scope(state: GraphState) -> GraphState:
    return {
        **state,
        "filters": {},
        "retrieved_docs": [],
        "citations": [],
        "final_answer": (
            "I am specialized in smartphone product discovery, spec comparisons, and store return/warranty policies. "
            "Please ask a product or order-policy question!"
        )
    }


# --- Conditional Edges ---
def route_edge(state: GraphState) -> Literal["extract_filters", "out_of_scope"]:
    if state["intent"] == "out_of_scope":
        return "out_of_scope"
    return "extract_filters"


def grade_edge(state: GraphState) -> Literal["retrieve_docs", "generate_answer"]:
    if not state["is_relevant"] and state["retry_count"] <= 1:
        return "retrieve_docs"
    return "generate_answer"


# --- Compile LangGraph ---
def build_copilot_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("route_query", route_query)
    workflow.add_node("extract_filters", extract_filters)
    workflow.add_node("retrieve_docs", retrieve_docs)
    workflow.add_node("grade_retrieval", grade_retrieval)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("out_of_scope", handle_out_of_scope)

    workflow.set_entry_point("route_query")
    workflow.add_conditional_edges(
        "route_query",
        route_edge,
        {
            "extract_filters": "extract_filters",
            "out_of_scope": "out_of_scope",
        },
    )
    workflow.add_edge("extract_filters", "retrieve_docs")
    workflow.add_edge("retrieve_docs", "grade_retrieval")
    workflow.add_conditional_edges(
        "grade_retrieval",
        grade_edge,
        {
            "retrieve_docs": "retrieve_docs",
            "generate_answer": "generate_answer",
        },
    )
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("out_of_scope", END)

    return workflow.compile()


copilot_app = build_copilot_graph()
