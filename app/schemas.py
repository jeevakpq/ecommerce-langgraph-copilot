from typing import List, Optional, Literal, TypedDict, Dict, Any
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    intent: Literal["product_search", "policy_inquiry", "out_of_scope"] = Field(
        description="Classify user query intent."
    )
    reasoning: str = Field(description="Brief reason for routing decision.")


class SearchFilters(BaseModel):
    semantic_query: str = Field(description="Core product search query for semantic/lexical matching")
    max_price: Optional[int] = Field(default=None, description="Maximum price budget in INR if mentioned")
    min_rating: Optional[float] = Field(default=None, description="Minimum star rating (1.0 to 5.0) if mentioned")
    brand: Optional[str] = Field(default=None, description="Normalized brand name if specified")
    sort_by: Optional[Literal["relevance", "price_desc", "price_asc", "rating_desc"]] = Field(
        default="relevance",
        description="Use 'price_desc' for highest/most expensive, 'price_asc' for cheapest/lowest price, 'rating_desc' for highest rated, else 'relevance'."
    )



class GradeDecision(BaseModel):
    is_relevant: bool = Field(
        description="True if retrieved documents contain sufficient grounded info to answer the user query."
    )
    rewritten_query: Optional[str] = Field(
        default=None, description="Improved search query if is_relevant is False."
    )


class GraphState(TypedDict):
    user_query: str
    intent: str
    filters: Dict[str, Any]
    retrieved_docs: List[Dict[str, Any]]
    is_relevant: bool
    retry_count: int
    final_answer: str
    citations: List[str]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, example="Best 5G phone under 20000 with good camera and fast charging")


class ChatResponse(BaseModel):
    answer: str
    intent: str
    applied_filters: Dict[str, Any]
    citations: List[str]
    retries_used: int
