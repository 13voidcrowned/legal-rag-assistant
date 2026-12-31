# Capstone Evaluation Results: Legal Document Assistant (RAG)

## Experiment 1: RAG Dense vs BM25 Baseline

| Metric | RAG Dense (`all-MiniLM-L6-v2` + FAISS) | BM25 Sparse Baseline | Improvement |
|---|:---:|:---:|:---:|
| **Hit@3 Retrieval Rate** | **92.0%** | 88.0% | **+4.0%** |
| **Citation Accuracy** | **88.0%** | N/A (No LLM Synthesis) | — |
| **Mean Latency (ms)** | 20.46 ms | 3.73 ms | — |

## Experiment 2: Embedding Model Ablation

| Embedding Model | Architecture Type | Vector Dim | Hit@1 | Hit@3 | Latency (ms) |
|---|---|:---:|:---:|:---:|:---:|
| `all-MiniLM-L6-v2` | General Purpose (MiniLM) | 384 | 80.0% | **92.0%** | 7.35 ms |
| `nlpaueb/legal-bert-base-uncased` | Domain-Tuned (Legal-BERT) | 768 | 32.0% | **44.0%** | 32.07 ms |

## Experiment 3: Confidence Threshold Calibration

| Threshold (θ) | False Positive Rate (FPR) | False Negative Rate (FNR) | Precision | Recall | F1 Score | Accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.45** | 20.0% | 0.0% | 96.15% | 100.0% | **98.04%** | 96.67% |
| **0.55** **(Calibrated Default)** | 0.0% | 0.0% | 100.0% | 100.0% | **100.0%** | 100.0% |
| **0.65** | 0.0% | 20.0% | 100.0% | 80.0% | **88.89%** | 83.33% |

