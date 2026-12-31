"""
dense_retriever.py - FAISS dense retrieval using sentence-transformers.
"""

import os
import json
from typing import List, Dict, Any, Optional
import faiss

from src.embeddings import load_sentence_transformer


class IndexCompatibilityError(Exception):
    """Raised when index files, manifest, or embedding model are incompatible."""
    pass


class DenseRetriever:
    """
    Performs cosine similarity search against indexed legal sections using FAISS.
    Validates embedding model, vector dimensions, and corpus count against index_manifest.json.
    """

    def __init__(
        self,
        index_dir: str = "data/index",
        embedding_model_name: str = "all-MiniLM-L6-v2"
    ):
        self.index_dir = index_dir
        self.faiss_path = os.path.join(index_dir, "faiss_index.bin")
        self.metadata_path = os.path.join(index_dir, "chunks_metadata.json")
        self.manifest_path = os.path.join(index_dir, "index_manifest.json")

        if not os.path.exists(self.faiss_path) or not os.path.exists(self.metadata_path):
            raise FileNotFoundError(
                f"Index files missing in {index_dir}. Please run indexer first."
            )

        if not os.path.exists(self.manifest_path):
            raise IndexCompatibilityError(
                f"Index manifest missing in {index_dir} (expected {self.manifest_path}). "
                "Cannot verify index and model compatibility."
            )

        print(f"[*] Loading FAISS index from {self.faiss_path}...")
        self.index = faiss.read_index(self.faiss_path)
        
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata: List[Dict[str, Any]] = json.load(f)

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        self.embedding_model_name = embedding_model_name
        self.model = load_sentence_transformer(embedding_model_name)

        # Validate compatibility before serving queries
        self.validate_index_compatibility()

    def validate_index_compatibility(self) -> None:
        """
        Validates index files, model dimensions, and corpus counts against index_manifest.json.
        Raises IndexCompatibilityError on any discrepancy.
        """
        manifest_model = self.manifest.get("embedding_model")
        if manifest_model and manifest_model != self.embedding_model_name:
            raise IndexCompatibilityError(
                f"Embedding model mismatch: DenseRetriever initialized with model '{self.embedding_model_name}', "
                f"but index manifest specifies '{manifest_model}'."
            )

        model_dim = (
            self.model.get_embedding_dimension()
            if hasattr(self.model, "get_embedding_dimension")
            else self.model.get_sentence_embedding_dimension()
        )
        faiss_dim = self.index.d
        manifest_dim = self.manifest.get("dimension")

        if manifest_dim is not None and manifest_dim != faiss_dim:
            raise IndexCompatibilityError(
                f"Dimension mismatch: index manifest specifies dimension {manifest_dim}, "
                f"but FAISS index dimension is {faiss_dim}."
            )

        if model_dim != faiss_dim:
            raise IndexCompatibilityError(
                f"Dimension mismatch: embedding model '{self.embedding_model_name}' produces "
                f"{model_dim}-dim vectors, but FAISS index expects {faiss_dim}-dim vectors."
            )

        manifest_chunks = self.manifest.get("total_chunks")
        faiss_vectors = self.index.ntotal
        meta_count = len(self.metadata)

        if faiss_vectors != meta_count:
            raise IndexCompatibilityError(
                f"Corpus count mismatch: FAISS index contains {faiss_vectors} vectors, "
                f"but metadata file contains {meta_count} entries."
            )

        if manifest_chunks is not None and manifest_chunks != meta_count:
            raise IndexCompatibilityError(
                f"Corpus count mismatch: index manifest specifies {manifest_chunks} chunks, "
                f"but metadata contains {meta_count} records (FAISS has {faiss_vectors})."
            )

    def get_manifest_info(self) -> Dict[str, Any]:
        """Returns verified manifest data."""
        return dict(self.manifest)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        act_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Embeds the query and searches the FAISS index.
        Returns top_k most similar chunks sorted by cosine similarity.
        """
        # Embed and normalize query vector
        query_vec = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vec)

        # Retrieve more candidates if filtering by act
        search_k = top_k * 4 if act_filter else top_k
        search_k = min(search_k, len(self.metadata))

        scores, indices = self.index.search(query_vec, search_k)
        scores = scores[0]
        indices = indices[0]

        results = []
        for idx, score in zip(indices, scores):
            if idx < 0 or idx >= len(self.metadata):
                continue
            chunk = dict(self.metadata[idx])
            
            # Apply act filter if specified
            if act_filter and act_filter.lower() not in chunk["act_name"].lower():
                continue

            chunk["score"] = float(score)  # Cosine similarity between -1 and 1
            results.append(chunk)

            if len(results) >= top_k:
                break

        return results
