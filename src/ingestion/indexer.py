"""
indexer.py - Builds and persists FAISS dense vector store and BM25 sparse index.
"""

import os
import json
import pickle
import re
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from rank_bm25 import BM25Okapi

from src.embeddings import load_sentence_transformer
from .pdf_extractor import extract_act_text
from .chunker import LegalSectionChunker


def tokenize_text(text: str) -> List[str]:
    """Tokenize text for BM25 indexing."""
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())


class LegalIndexer:
    """
    Handles end-to-end ingestion, dense FAISS indexing, BM25 indexing,
    and index persistence.
    """

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        index_dir: str = "data/index"
    ):
        self.embedding_model_name = embedding_model_name
        self.index_dir = index_dir
        os.makedirs(self.index_dir, exist_ok=True)
        
        self.model = load_sentence_transformer(embedding_model_name)
        self.chunker = LegalSectionChunker()

    def process_and_index_documents(
        self,
        raw_dir: str = "data/raw",
        specific_files: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Extracts, chunks, embeds, and indexes all PDFs in raw_dir.
        """
        if specific_files:
            pdf_files = [f for f in specific_files if f.lower().endswith(".pdf")]
        else:
            pdf_files = [
                os.path.join(raw_dir, f)
                for f in os.listdir(raw_dir)
                if f.lower().endswith(".pdf")
            ]

        if not pdf_files:
            raise ValueError(f"No PDF files found in {raw_dir}")

        all_chunks: List[Dict[str, Any]] = []
        doc_summaries = []

        print(f"[*] Processing {len(pdf_files)} PDF documents...")
        for pdf_path in pdf_files:
            print(f"  -> Ingesting: {os.path.basename(pdf_path)}")
            extracted = extract_act_text(pdf_path)
            chunks = self.chunker.parse_sections(extracted)
            all_chunks.extend(chunks)
            doc_summaries.append({
                "file": os.path.basename(pdf_path),
                "act_name": extracted["act_name"],
                "pages": extracted["total_pages"],
                "chunks": len(chunks)
            })
            print(f"     Extracted {len(chunks)} chunks from {extracted['act_name']}.")

        print(f"[*] Total chunks across corpus: {len(all_chunks)}")

        # Dense Embedding & FAISS Indexing
        print(f"[*] Generating dense embeddings with {self.embedding_model_name}...")
        texts = [chunk["content"] for chunk in all_chunks]
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True)
        
        # L2-normalize vectors for exact Cosine Similarity with IndexFlatIP
        faiss.normalize_L2(embeddings)
        dimension = embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(dimension)
        faiss_index.add(embeddings)
        print(f"[*] FAISS index built with {faiss_index.ntotal} vectors (dimension {dimension}).")

        # Sparse BM25 Indexing
        print("[*] Building BM25 sparse index...")
        tokenized_corpus = [tokenize_text(t) for t in texts]
        bm25_index = BM25Okapi(tokenized_corpus)

        # Save to disk
        faiss_path = os.path.join(self.index_dir, "faiss_index.bin")
        faiss.write_index(faiss_index, faiss_path)

        bm25_path = os.path.join(self.index_dir, "bm25_index.pkl")
        with open(bm25_path, "wb") as f:
            pickle.dump({"bm25": bm25_index, "tokenized_corpus": tokenized_corpus}, f)

        metadata_path = os.path.join(self.index_dir, "chunks_metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, indent=2, ensure_ascii=False)

        summary_path = os.path.join(self.index_dir, "index_manifest.json")
        manifest = {
            "embedding_model": self.embedding_model_name,
            "dimension": dimension,
            "total_chunks": len(all_chunks),
            "documents": doc_summaries
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"[+] Indices and metadata successfully persisted to {self.index_dir}/")
        return manifest


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    indexer = LegalIndexer()
    indexer.process_and_index_documents()
