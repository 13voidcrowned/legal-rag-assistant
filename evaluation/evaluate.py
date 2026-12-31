"""
evaluate.py - Automated Capstone Evaluation Suite.
Implements:
- Experiment 1: RAG (Dense) vs BM25 Baseline (Hit@3, Citation Accuracy)
- Experiment 2: Embedding Model Ablation (all-MiniLM-L6-v2 vs Legal-BERT on Hit@3)
- Experiment 3: Confidence Threshold Calibration (0.45, 0.55, 0.65 - FPR, FNR, F1)
"""

import os
import sys
import json
import time
from typing import Dict, List, Any, Optional
import numpy as np
import faiss

# Ensure root directory is on python path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.embeddings import load_sentence_transformer
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.confidence import ConfidenceScorer
from src.generation.rag_chain import LegalRAGChain


def normalize_section_str(sec_str: str) -> str:
    """Normalize section string for exact comparison (e.g. 'Section 66D' -> '66D')."""
    if not sec_str:
        return ""
    return sec_str.replace("Section", "").replace(" ", "").upper()


def check_hit_at_k(retrieved_chunks: List[Dict[str, Any]], expected_sec: str, k: int = 3) -> bool:
    """Check if expected section appears in top k retrieved chunks."""
    if not expected_sec:
        return False
    norm_expected = normalize_section_str(expected_sec)
    for chunk in retrieved_chunks[:k]:
        norm_chunk_sec = normalize_section_str(chunk.get("section_number", ""))
        if norm_expected in norm_chunk_sec or norm_chunk_sec in norm_expected:
            return True
    return False


def run_experiment_1(ground_truth: List[Dict[str, Any]], chain: LegalRAGChain) -> Dict[str, Any]:
    """
    Experiment 1: RAG Dense vs BM25 Keyword Search Baseline.
    Measures: Hit@3, Citation Accuracy, Mean Retrieval Time.
    """
    print("\n" + "=" * 60)
    print("RUNNING EXPERIMENT 1: Dense RAG vs BM25 Keyword Baseline")
    print("=" * 60)

    in_domain_items = [item for item in ground_truth if item["is_in_domain"]]
    total_queries = len(in_domain_items)

    dense_hit3_count = 0
    bm25_hit3_count = 0
    citation_correct_count = 0
    dense_times = []
    bm25_times = []
    
    detailed_results = []

    for idx, item in enumerate(in_domain_items, 1):
        q = item["query"]
        expected_sec = item["expected_section"]

        # Dense retrieval
        t0 = time.time()
        dense_chunks = chain.retriever.retrieve(q, top_k=3)
        dense_times.append(time.time() - t0)
        dense_hit = check_hit_at_k(dense_chunks, expected_sec, k=3)
        if dense_hit:
            dense_hit3_count += 1

        # BM25 retrieval
        t0 = time.time()
        bm25_chunks = chain.bm25_retriever.retrieve(q, top_k=3)
        bm25_times.append(time.time() - t0)
        bm25_hit = check_hit_at_k(bm25_chunks, expected_sec, k=3)
        if bm25_hit:
            bm25_hit3_count += 1

        # RAG Generation & Citation check
        rag_res = chain.run(q, top_k=3)
        cited_sections = rag_res.get("cited_sections", [])
        norm_expected = normalize_section_str(expected_sec)
        citation_hit = any(
            norm_expected in normalize_section_str(c) or normalize_section_str(c) in norm_expected
            for c in cited_sections
        )
        if citation_hit:
            citation_correct_count += 1

        detailed_results.append({
            "id": item["id"],
            "query": q,
            "expected_section": expected_sec,
            "dense_top1": dense_chunks[0]["section_number"] if dense_chunks else "None",
            "dense_hit3": dense_hit,
            "bm25_top1": bm25_chunks[0]["section_number"] if bm25_chunks else "None",
            "bm25_hit3": bm25_hit,
            "cited_sections": cited_sections,
            "citation_hit": citation_hit
        })

        print(f"[{idx}/{total_queries}] Query: '{q[:45]}...' | Dense Hit@3: {dense_hit} | BM25 Hit@3: {bm25_hit} | Citation: {citation_hit}")

    dense_hit3_acc = round((dense_hit3_count / total_queries) * 100, 2)
    bm25_hit3_acc = round((bm25_hit3_count / total_queries) * 100, 2)
    citation_acc = round((citation_correct_count / total_queries) * 100, 2)

    results = {
        "total_evaluated": total_queries,
        "dense_rag": {
            "hit_at_3": dense_hit3_acc,
            "citation_accuracy": citation_acc,
            "mean_retrieval_latency_ms": round(float(np.mean(dense_times) * 1000), 2)
        },
        "bm25_baseline": {
            "hit_at_3": bm25_hit3_acc,
            "mean_retrieval_latency_ms": round(float(np.mean(bm25_times) * 1000), 2)
        },
        "improvement_hit_at_3": round(dense_hit3_acc - bm25_hit3_acc, 2),
        "details": detailed_results
    }
    return results


def run_experiment_2(ground_truth: List[Dict[str, Any]], index_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Experiment 2: Embedding Model Ablation.
    Compares all-MiniLM-L6-v2 vs nlpaueb/legal-bert-base-uncased on Hit@3.
    """
    print("\n" + "=" * 60)
    print("RUNNING EXPERIMENT 2: Embedding Model Ablation (MiniLM vs Legal-BERT)")
    print("=" * 60)

    if index_dir is None:
        index_dir = os.path.join(ROOT_DIR, "data", "index")

    with open(os.path.join(index_dir, "chunks_metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)

    in_domain_items = [item for item in ground_truth if item["is_in_domain"]]
    total_queries = len(in_domain_items)

    models_to_test = [
        {"name": "all-MiniLM-L6-v2", "type": "General Purpose (MiniLM)"},
        {"name": "nlpaueb/legal-bert-base-uncased", "type": "Domain-Tuned (Legal-BERT)"}
    ]

    ablation_results = {}

    for m_cfg in models_to_test:
        model_name = m_cfg["name"]
        print(f"[*] Testing embedding model: {model_name}...")
        st_model = load_sentence_transformer(model_name)
        
        # Encode corpus
        corpus_texts = [c["content"] for c in metadata]
        corpus_embs = st_model.encode(corpus_texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
        faiss.normalize_L2(corpus_embs)
        
        dim = corpus_embs.shape[1]
        temp_index = faiss.IndexFlatIP(dim)
        temp_index.add(corpus_embs)

        hit3_count = 0
        hit1_count = 0
        latencies = []

        for item in in_domain_items:
            q = item["query"]
            t0 = time.time()
            q_emb = st_model.encode([q], convert_to_numpy=True)
            faiss.normalize_L2(q_emb)
            scores, indices = temp_index.search(q_emb, 3)
            latencies.append(time.time() - t0)

            retrieved = [metadata[i] for i in indices[0] if i >= 0]
            if check_hit_at_k(retrieved, item["expected_section"], k=1):
                hit1_count += 1
            if check_hit_at_k(retrieved, item["expected_section"], k=3):
                hit3_count += 1

        hit3_score = round((hit3_count / total_queries) * 100, 2)
        hit1_score = round((hit1_count / total_queries) * 100, 2)

        ablation_results[model_name] = {
            "model_type": m_cfg["type"],
            "dimension": dim,
            "hit_at_1": hit1_score,
            "hit_at_3": hit3_score,
            "mean_latency_ms": round(float(np.mean(latencies) * 1000), 2)
        }
        print(f"  -> {m_cfg['type']}: Hit@1={hit1_score}%, Hit@3={hit3_score}%")

    return ablation_results


def run_experiment_3(ground_truth: List[Dict[str, Any]], retriever: DenseRetriever) -> Dict[str, Any]:
    """
    Experiment 3: Confidence Threshold Calibration.
    Tests thresholds: 0.45, 0.55, 0.65 across in-domain and out-of-domain queries.
    Measures: False Positive Rate (FPR), False Negative Rate (FNR), Precision, Recall, F1.
    """
    print("\n" + "=" * 60)
    print("RUNNING EXPERIMENT 3: Confidence Threshold Calibration")
    print("=" * 60)

    scorer = ConfidenceScorer()
    thresholds = [0.45, 0.55, 0.65]
    total_items = len(ground_truth)

    # Pre-retrieve top-1 scores for all ground-truth items
    query_scores = []
    for item in ground_truth:
        chunks = retriever.retrieve(item["query"], top_k=1)
        top_score = chunks[0]["score"] if chunks else 0.0
        query_scores.append({
            "id": item["id"],
            "query": item["query"],
            "is_in_domain": item["is_in_domain"],
            "score": top_score
        })

    calibration_results = {}

    for th in thresholds:
        # True Positive (TP): in-domain and accepted (score >= th)
        # False Positive (FP): out-of-domain but incorrectly accepted (score >= th)
        # True Negative (TN): out-of-domain and correctly rejected (score < th)
        # False Negative (FN): in-domain but incorrectly rejected (score < th)
        tp = fp = tn = fn = 0

        for q in query_scores:
            accepted = q["score"] >= th
            if q["is_in_domain"]:
                if accepted:
                    tp += 1
                else:
                    fn += 1
            else:
                if accepted:
                    fp += 1
                else:
                    tn += 1

        total_positives = tp + fn  # All in-domain items
        total_negatives = tn + fp  # All out-of-domain items

        fpr = round((fp / total_negatives * 100) if total_negatives > 0 else 0.0, 2)
        fnr = round((fn / total_positives * 100) if total_positives > 0 else 0.0, 2)
        precision = round((tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0, 2)
        recall = round((tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0, 2)
        f1 = round((2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0, 2)
        accuracy = round(((tp + tn) / total_items * 100), 2)

        calibration_results[str(th)] = {
            "threshold": th,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "FPR_percent": fpr,
            "FNR_percent": fnr,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "overall_accuracy": accuracy
        }

        print(f"Threshold: {th:.2f} | FPR: {fpr}% | FNR: {fnr}% | Precision: {precision}% | Recall: {recall}% | F1: {f1}% | Acc: {accuracy}%")

    return calibration_results


def generate_markdown_summary(exp1: Dict[str, Any], exp2: Dict[str, Any], exp3: Dict[str, Any]) -> str:
    """Formats all evaluation results into a clean markdown table."""
    md = "# Capstone Evaluation Results: Legal Document Assistant (RAG)\n\n"
    
    # Table 1: RAG vs BM25
    md += "## Experiment 1: RAG Dense vs BM25 Baseline\n\n"
    md += "| Metric | RAG Dense (`all-MiniLM-L6-v2` + FAISS) | BM25 Sparse Baseline | Improvement |\n"
    md += "|---|:---:|:---:|:---:|\n"
    md += f"| **Hit@3 Retrieval Rate** | **{exp1['dense_rag']['hit_at_3']}%** | {exp1['bm25_baseline']['hit_at_3']}% | **+{exp1['improvement_hit_at_3']}%** |\n"
    md += f"| **Citation Accuracy** | **{exp1['dense_rag']['citation_accuracy']}%** | N/A (No LLM Synthesis) | — |\n"
    md += f"| **Mean Latency (ms)** | {exp1['dense_rag']['mean_retrieval_latency_ms']} ms | {exp1['bm25_baseline']['mean_retrieval_latency_ms']} ms | — |\n\n"

    # Table 2: Embedding Ablation
    md += "## Experiment 2: Embedding Model Ablation\n\n"
    md += "| Embedding Model | Architecture Type | Vector Dim | Hit@1 | Hit@3 | Latency (ms) |\n"
    md += "|---|---|:---:|:---:|:---:|:---:|\n"
    for m_name, d in exp2.items():
        md += f"| `{m_name}` | {d['model_type']} | {d['dimension']} | {d['hit_at_1']}% | **{d['hit_at_3']}%** | {d['mean_latency_ms']} ms |\n"
    md += "\n"

    # Table 3: Threshold Calibration
    md += "## Experiment 3: Confidence Threshold Calibration\n\n"
    md += "| Threshold (θ) | False Positive Rate (FPR) | False Negative Rate (FNR) | Precision | Recall | F1 Score | Accuracy |\n"
    md += "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n"
    for th_str, d in exp3.items():
        opt_tag = " **(Calibrated Default)**" if float(th_str) == 0.55 else ""
        md += f"| **{th_str}**{opt_tag} | {d['FPR_percent']}% | {d['FNR_percent']}% | {d['precision']}% | {d['recall']}% | **{d['f1_score']}%** | {d['overall_accuracy']}% |\n"
    md += "\n"

    return md


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    gt_path = os.path.join(ROOT_DIR, "evaluation", "ground_truth.json")
    with open(gt_path, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    print(f"[*] Loaded {len(ground_truth)} benchmark questions from {gt_path}")
    
    index_dir = os.path.join(ROOT_DIR, "data", "index")
    chain = LegalRAGChain(index_dir=index_dir, llm_provider="ollama", llm_model="llama3.2")
    
    # Run Experiment 1
    exp1_res = run_experiment_1(ground_truth, chain)

    # Run Experiment 2
    exp2_res = run_experiment_2(ground_truth, index_dir=index_dir)

    # Run Experiment 3
    exp3_res = run_experiment_3(ground_truth, chain.retriever)

    # Compile all results
    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment_1_rag_vs_bm25": exp1_res,
        "experiment_2_embedding_ablation": exp2_res,
        "experiment_3_confidence_calibration": exp3_res
    }

    results_dir = os.path.join(ROOT_DIR, "evaluation", "results")
    os.makedirs(results_dir, exist_ok=True)
    
    json_path = os.path.join(results_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    md_summary = generate_markdown_summary(exp1_res, exp2_res, exp3_res)
    md_path = os.path.join(results_dir, "summary_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_summary)

    print(f"\n[+] Full benchmark results saved to {json_path}")
    print(f"[+] Summary report saved to {md_path}")
    print("\n" + md_summary)


if __name__ == "__main__":
    main()
