import os
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from data.sample_data import CATALOG_ITEMS, POLICY_DOCS


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", str(text).lower())


class HybridCatalogRetriever:
    def __init__(
        self,
        data_path: Optional[str] = None,
        cache_dir: str = "artifacts",
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 256,
        force_rebuild: bool = False,
    ):
        self.data_path = data_path or os.getenv("CATALOG_DATA_PATH")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.batch_size = batch_size

        self.encoder = SentenceTransformer(self.model_name)
        self.index_path = self.cache_dir / "catalog.faiss"
        self.meta_path = self.cache_dir / "metadata.parquet"
        self.sig_path = self.cache_dir / "dataset.sig"

        current_sig = self._compute_signature()

        if (
            not force_rebuild
            and self.index_path.exists()
            and self.meta_path.exists()
            and self.sig_path.exists()
            and self.sig_path.read_text().strip() == current_sig
        ):
            self._load_from_disk()
        else:
            df = self._load_and_standardize_dataframe()
            self._build_and_persist(df, current_sig)

    def _compute_signature(self) -> str:
        raw = f"{self.model_name}|"
        if self.data_path and Path(self.data_path).exists():
            stat = Path(self.data_path).stat()
            raw += f"{Path(self.data_path).resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
        else:
            raw += f"sample_data_{len(CATALOG_ITEMS)}_{len(POLICY_DOCS)}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _load_and_standardize_dataframe(self) -> pd.DataFrame:
        if self.data_path and Path(self.data_path).exists():
            path = Path(self.data_path)
            if path.suffix.lower() == ".parquet":
                df = pd.read_parquet(path)
            elif path.suffix.lower() == ".csv":
                df = pd.read_csv(path, low_memory=False)
            else:
                raise ValueError(f"Unsupported file format: {path.suffix}. Use .parquet or .csv")

            col_map = {
                "product_id": "sku",
                "id": "sku",
                "name": "title",
                "product_name": "title",
                "discounted_price": "price",
                "actual_price": "price",
                "ratings": "rating",
                "description": "specs",
                "about_product": "specs",
                "review": "reviews_summary",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns and v not in df.columns})

            if "sku" not in df.columns:
                df["sku"] = [f"SKU-{i:06d}" for i in range(len(df))]
            if "title" not in df.columns:
                df["title"] = "Unknown Product"
            if "brand" not in df.columns:
                df["brand"] = df["title"].astype(str).str.split().str[0]
            if "specs" not in df.columns:
                df["specs"] = ""
            if "reviews_summary" not in df.columns:
                df["reviews_summary"] = ""

            df["price"] = (
                df["price"].astype(str).str.replace(r"[^\d.]", "", regex=True).replace("", "0").astype(float).astype(int)
                if "price" in df.columns
                else 0
            )
            df["rating"] = (
                pd.to_numeric(df["rating"], errors="coerce").fillna(0.0).astype(float)
                if "rating" in df.columns
                else 0.0
            )
            df["category"] = "product"

            keep_cols = ["sku", "title", "brand", "category", "price", "rating", "specs", "reviews_summary"]
            catalog_df = df[keep_cols].fillna({"brand": "Generic", "specs": "", "reviews_summary": ""})
        else:
            catalog_df = pd.DataFrame(CATALOG_ITEMS)

        policy_df = pd.DataFrame(POLICY_DOCS)
        combined_df = pd.concat([catalog_df, policy_df], ignore_index=True)

        combined_df["search_text"] = (
            "SKU: " + combined_df["sku"].astype(str)
            + " | Title: " + combined_df["title"].astype(str)
            + " | Brand: " + combined_df["brand"].astype(str)
            + " | Price: " + combined_df["price"].astype(str)
            + " | Rating: " + combined_df["rating"].astype(str)
            + " | Specs: " + combined_df["specs"].astype(str).str.slice(0, 400)
            + " | Reviews: " + combined_df["reviews_summary"].astype(str).str.slice(0, 250)
        )
        return combined_df

    def _build_and_persist(self, df: pd.DataFrame, signature: str) -> None:
        texts = df["search_text"].tolist()
        n_docs = len(texts)
        print(f"[Retriever] Encoding {n_docs:,} records with {self.model_name} (batch_size={self.batch_size})...")

        embeddings = self.encoder.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=n_docs > 5000,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        dim = embeddings.shape[1]

        if n_docs >= 10_000:
            nlist = min(int(4 * np.sqrt(n_docs)), n_docs // 10)
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.add(embeddings)
            index.nprobe = min(32, nlist)
        else:
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)

        faiss.write_index(index, str(self.index_path))
        df.to_parquet(self.meta_path, index=False)
        self.sig_path.write_text(signature)

        self.index = index
        self.df = df
        print(f"[Retriever] Cached FAISS index & metadata to '{self.cache_dir}/'.")

    def _load_from_disk(self) -> None:
        self.index = faiss.read_index(str(self.index_path))
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = 32
        self.df = pd.read_parquet(self.meta_path)
        print(f"[Retriever] Loaded {len(self.df):,} cached records from '{self.cache_dir}/'.")

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        max_price: Optional[int] = None,
        min_rating: Optional[float] = None,
        brand: Optional[str] = None,
        top_k: int = 3,
        candidate_pool: int = 300,
        alpha: float = 0.65,
    ) -> List[Dict[str, Any]]:
        k = min(candidate_pool, len(self.df))
        q_emb = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        dense_scores, candidate_indices = self.index.search(q_emb, k)

        valid_mask = candidate_indices[0] >= 0
        indices = candidate_indices[0][valid_mask]
        d_scores = dense_scores[0][valid_mask]

        if len(indices) == 0:
            return []

        candidates = self.df.iloc[indices].copy()
        candidates["dense_score"] = d_scores

        if category:
            candidates = candidates[candidates["category"] == category]
        if category == "product":
            if max_price is not None:
                candidates = candidates[candidates["price"] <= max_price]
            if min_rating is not None:
                candidates = candidates[candidates["rating"] >= min_rating]
            if brand:
                candidates = candidates[candidates["brand"].str.lower() == brand.lower()]

        if candidates.empty:
            return []

        tokenized_pool = [_tokenize(txt) for txt in candidates["search_text"].tolist()]
        bm25 = BM25Okapi(tokenized_pool)
        bm25_raw = np.array(bm25.get_scores(_tokenize(query)), dtype="float32")
        bm25_norm = bm25_raw / bm25_raw.max() if bm25_raw.max() > 0 else bm25_raw

        candidates["score"] = (alpha * candidates["dense_score"].to_numpy()) + ((1.0 - alpha) * bm25_norm)
        top_hits = candidates.sort_values("score", ascending=False).head(top_k)

        results: List[Dict[str, Any]] = []
        for _, row in top_hits.iterrows():
            results.append({
                "sku": row["sku"],
                "title": row["title"],
                "brand": row["brand"],
                "category": row["category"],
                "price": int(row["price"]),
                "rating": float(row["rating"]),
                "specs": row["specs"],
                "reviews_summary": row["reviews_summary"],
                "score": round(float(row["score"]), 4),
            })

        return results
