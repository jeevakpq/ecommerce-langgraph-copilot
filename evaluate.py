import time
import numpy as np
from app.graph import copilot_app

EVAL_SET = [
    {
        "query": "Suggest a 5G phone under 20000 with OIS camera and fast charging",
        "expected_skus": {"RM-N13P-5G", "IQ-Z9-5G"},
        "expected_intent": "product_search",
    },
    {
        "query": "Which phone has 100W charging and Snapdragon 7 Gen 3?",
        "expected_skus": {"OP-CE4-5G"},
        "expected_intent": "product_search",
    },
    {
        "query": "Can I return an opened phone if I don't like the color?",
        "expected_skus": {"POL-RET-01"},
        "expected_intent": "policy_inquiry",
    },
    {
        "query": "Write a Python script to reverse a linked list",
        "expected_skus": set(),
        "expected_intent": "out_of_scope",
    },
]


def run_benchmark():
    latencies = []
    intent_hits = 0
    recall_hits = 0

    for item in EVAL_SET:
        start = time.perf_counter()
        out = copilot_app.invoke({"user_query": item["query"]})
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        if out["intent"] == item["expected_intent"]:
            intent_hits += 1

        retrieved = set(out.get("citations", []))
        if not item["expected_skus"] and not retrieved:
            recall_hits += 1
        elif item["expected_skus"] & retrieved:
            recall_hits += 1

        print(f"Query: {item['query']}")
        print(f"  Intent: {out['intent']} | Citations: {list(retrieved)} | Latency: {elapsed_ms:.0f} ms\n")

    print("=== BENCHMARK SUMMARY ===")
    print(f"Router Accuracy : {intent_hits / len(EVAL_SET) * 100:.1f}%")
    print(f"Retrieval Recall: {recall_hits / len(EVAL_SET) * 100:.1f}%")
    print(f"P95 Latency     : {np.percentile(latencies, 95):.0f} ms")


if __name__ == "__main__":
    run_benchmark()
