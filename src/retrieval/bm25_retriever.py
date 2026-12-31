"""
bm25_retriever.py - BM25 sparse keyword retrieval baseline.
"""

import os
import json
import pickle
import re
from typing import List, Dict, Any, Optional
import numpy as np


def tokenize_query(query: str) -> List[str]:
    """Tokenize query for BM25 search."""
    return re.findall(r"\b[a-zA-Z0-9_]+\b", query.lower())


class BM25Retriever:
    """
    Performs BM25 keyword search across indexed legal sections.
    """

    def __init__(self, index_dir: str = "data/index"):
        self.index_dir = index_dir
        self.bm25_path = os.path.join(index_dir, "bm25_index.pkl")
        self.metadata_path = os.path.join(index_dir, "chunks_metadata.json")

        if not os.path.exists(self.bm25_path) or not os.path.exists(self.metadata_path):
            raise FileNotFoundError(
                f"Index files missing in {index_dir}. Please run indexer first."
            )

        with open(self.bm25_path, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata: List[Dict[str, Any]] = json.load(f)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        act_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Tokenizes query and returns top_k BM25 scored chunks.
        """
        tokenized_q = tokenize_query(query)
        if not tokenized_q:
            return []

        doc_scores = self.bm25.get_scores(tokenized_q)
        top_indices = np.argsort(doc_scores)[::-1]

        results = []
        for idx in top_indices:
            score = float(doc_scores[idx])
            chunk = dict(self.metadata[idx])

            if act_filter and act_filter.lower() not in chunk["act_name"].lower():
                continue

            chunk["score"] = score
            results.append(chunk)

            if len(results) >= top_k:
                break

        return results
