"""
rag_chain.py - End-to-end Legal RAG Orchestration Chain.
Links dense retrieval, confidence scoring, grounded prompt synthesis, and LLM generation.
"""

import time
import re
from typing import Dict, Any, List, Optional

from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.confidence import ConfidenceScorer
from src.generation.prompts import LEGAL_SYSTEM_PROMPT, format_rag_prompt
from src.generation.llm import get_llm_client, BaseLLMClient


class LegalRAGChain:
    """
    End-to-end Legal RAG pipeline.
    Combines dense retrieval, confidence scoring, hallucination mitigation, and LLM generation.
    """

    def __init__(
        self,
        index_dir: str = "data/index",
        llm_provider: str = "auto",
        llm_model: Optional[str] = None,
        api_key: Optional[str] = None,
        default_threshold: float = 0.55
    ):
        self.retriever = DenseRetriever(index_dir=index_dir)
        self.bm25_retriever = BM25Retriever(index_dir=index_dir)
        self.confidence_scorer = ConfidenceScorer(default_threshold=default_threshold)
        self.llm_client = get_llm_client(provider=llm_provider, model_name=llm_model, api_key=api_key)

    def extract_section_citations(self, text: str) -> List[str]:
        """Extract explicit section mentions like 'Section 66', 'Section 43A'."""
        if not text:
            return []
        matches = re.findall(r"\b(?:Section|Sec\.?)\s+([0-9]{1,4}[A-Z]?)\b", text, re.IGNORECASE)
        seen = set()
        citations = []
        for m in matches:
            formatted = f"Section {m.upper()}"
            if formatted not in seen:
                seen.add(formatted)
                citations.append(formatted)
        return citations

    @staticmethod
    def _normalize_act_name(act_name: str) -> str:
        """Normalizes act string for comparison."""
        if not act_name:
            return ""
        act_lower = act_name.lower()
        if "information technology" in act_lower or "it act" in act_lower:
            return "Information Technology Act, 2000"
        if "bharatiya nyaya" in act_lower or "bns" in act_lower:
            return "Bharatiya Nyaya Sanhita, 2023"
        return act_name.strip()

    def verify_citations(
        self,
        text: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Extracts citations from text and validates both section number and Act name
        against retrieved context chunk metadata.
        """
        if not text:
            return {
                "status": "NO_CITATIONS",
                "verified_citations": [],
                "unverified_citations": [],
                "has_hallucinated_citations": False
            }

        # Build index of valid statutory provisions from retrieved context
        # Key: (normalized_act, normalized_section_num) -> chunk
        valid_chunks_map = {}
        valid_sections_by_num = {}
        for chunk in retrieved_chunks:
            norm_act = self._normalize_act_name(chunk.get("act_name", ""))
            sec_num = chunk.get("section_number", "").replace("Section", "").replace("Sec.", "").strip().upper()
            valid_chunks_map[(norm_act, sec_num)] = chunk
            if sec_num not in valid_sections_by_num:
                valid_sections_by_num[sec_num] = []
            valid_sections_by_num[sec_num].append(chunk)

        # Regex for section mentions with optional nearby Act name
        # e.g., 'Section 66 of the Information Technology Act', 'Section 303, BNS'
        pattern = re.compile(
            r"\b(?:Section|Sec\.?)\s+([0-9]{1,4}[A-Z]?)"
            r"(?:[,\s]+(?:of\s+(?:the\s+)?)?([A-Za-z\s,0-9]+?(?:Act|Sanhita|BNS|IT Act)))?",
            re.IGNORECASE
        )

        extracted_raw = self.extract_section_citations(text)
        if not extracted_raw:
            return {
                "status": "NO_CITATIONS",
                "verified_citations": [],
                "unverified_citations": [],
                "has_hallucinated_citations": False
            }

        verified = []
        unverified = []
        seen_verified = set()

        for match in pattern.finditer(text):
            sec_digits = match.group(1).upper()
            act_mention = match.group(2)
            formatted_sec = f"Section {sec_digits}"

            matched_chunk = None

            if act_mention:
                norm_act_mention = self._normalize_act_name(act_mention)
                matched_chunk = valid_chunks_map.get((norm_act_mention, sec_digits))
                if not matched_chunk:
                    # Check if section number exists in valid sections but under another act
                    existing = valid_sections_by_num.get(sec_digits)
                    if existing:
                        unverified.append({
                            "section_number": formatted_sec,
                            "cited_act": norm_act_mention,
                            "actual_act": existing[0].get("act_name"),
                            "reason": f"Section {sec_digits} exists in retrieved context under {existing[0].get('act_name')}, not {norm_act_mention}."
                        })
                    else:
                        unverified.append({
                            "section_number": formatted_sec,
                            "cited_act": norm_act_mention,
                            "reason": f"{formatted_sec} of {norm_act_mention} was not found in retrieved statutory context."
                        })
                    continue
            else:
                # No Act explicitly mentioned in match; verify against available retrieved sections
                chunks_for_sec = valid_sections_by_num.get(sec_digits)
                if chunks_for_sec:
                    matched_chunk = chunks_for_sec[0]
                else:
                    unverified.append({
                        "section_number": formatted_sec,
                        "cited_act": "Unknown",
                        "reason": f"{formatted_sec} was not found in retrieved statutory context."
                    })
                    continue

            if matched_chunk and formatted_sec not in seen_verified:
                seen_verified.add(formatted_sec)
                verified.append({
                    "section_number": formatted_sec,
                    "act_name": matched_chunk.get("act_name"),
                    "section_title": matched_chunk.get("section_title"),
                    "chunk_id": matched_chunk.get("chunk_id")
                })

        # Ensure any section extracted via simple extractor is also accounted for
        for sec in extracted_raw:
            if sec not in seen_verified and not any(u["section_number"] == sec for u in unverified):
                digits = sec.replace("Section", "").strip().upper()
                if digits in valid_sections_by_num:
                    chunk = valid_sections_by_num[digits][0]
                    verified.append({
                        "section_number": sec,
                        "act_name": chunk.get("act_name"),
                        "section_title": chunk.get("section_title"),
                        "chunk_id": chunk.get("chunk_id")
                    })
                    seen_verified.add(sec)
                else:
                    unverified.append({
                        "section_number": sec,
                        "cited_act": "Unknown",
                        "reason": f"{sec} was not found in retrieved statutory context."
                    })

        has_hallucinations = len(unverified) > 0
        if verified and not unverified:
            status = "ALL_VERIFIED"
        elif verified and unverified:
            status = "PARTIALLY_VERIFIED"
        elif not verified and unverified:
            status = "UNVERIFIED"
        else:
            status = "NO_CITATIONS"

        return {
            "status": status,
            "verified_citations": verified,
            "unverified_citations": unverified,
            "has_hallucinated_citations": has_hallucinations
        }

    def run(
        self,
        query: str,
        top_k: int = 3,
        act_filter: Optional[str] = None,
        threshold: Optional[float] = None,
        llm_client: Optional[BaseLLMClient] = None
    ) -> Dict[str, Any]:
        """
        Executes query retrieval, confidence gatekeeping, grounded generation,
        and citation verification against retrieved metadata.
        """
        start_time = time.time()

        # Step 1: Dense Semantic Retrieval
        retrieved_chunks = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            act_filter=act_filter
        )

        # Step 2: Calibrated Confidence Evaluation
        confidence = self.confidence_scorer.evaluate(
            retrieved_chunks=retrieved_chunks,
            custom_threshold=threshold,
            query=query,
            act_filter=act_filter
        )

        # Step 3: Hallucination Guard / Abstention Routing
        if not confidence["is_accepted"]:
            elapsed = round(time.time() - start_time, 3)
            return {
                "query": query,
                "status": confidence.get("status", "REJECTED"),
                "answer": confidence["message"],
                "confidence": confidence,
                "is_accepted": False,
                "cited_sections": [],
                "citation_verification": {
                    "status": "NO_CITATIONS",
                    "verified_citations": [],
                    "unverified_citations": [],
                    "has_hallucinated_citations": False
                },
                "retrieved_chunks": retrieved_chunks,
                "routed_to_llm": False,
                "execution_time_sec": elapsed
            }

        # Step 4: Grounded Prompt Formulation
        user_prompt = format_rag_prompt(query, retrieved_chunks)

        # Step 5: LLM Generation with explicit failure handling
        active_llm = llm_client if llm_client is not None else self.llm_client
        llm_error = None
        llm_response = None
        try:
            llm_response = active_llm.generate(
                system_prompt=LEGAL_SYSTEM_PROMPT,
                user_prompt=user_prompt
            )
        except Exception as e:
            llm_error = str(e)

        elapsed = round(time.time() - start_time, 3)

        # Explicit failure handling: Do not present failed output as valid answer
        if llm_error is not None:
            return {
                "query": query,
                "status": "ERROR",
                "error": f"LLM generation failed: {llm_error}",
                "error_code": "LLM_GENERATION_FAILED",
                "answer": None,
                "confidence": confidence,
                "is_accepted": False,
                "cited_sections": [],
                "citation_verification": {
                    "status": "UNVERIFIED",
                    "verified_citations": [],
                    "unverified_citations": [],
                    "has_hallucinated_citations": False,
                    "error": llm_error
                },
                "retrieved_chunks": retrieved_chunks,
                "routed_to_llm": True,
                "execution_time_sec": elapsed
            }

        # Step 6: Citation Verification against Retrieved Metadata
        verification_result = self.verify_citations(llm_response, retrieved_chunks)
        verified_sections = [
            vc["section_number"] for vc in verification_result["verified_citations"]
        ]

        # If LLM didn't explicitly format citation string, fall back to top retrieved chunk
        # ONLY if no hallucinated citations were detected
        if not verified_sections and retrieved_chunks and not verification_result["unverified_citations"]:
            top_sec = retrieved_chunks[0]["section_number"]
            verified_sections = [top_sec]
            verification_result["verified_citations"].append({
                "section_number": top_sec,
                "act_name": retrieved_chunks[0].get("act_name"),
                "section_title": retrieved_chunks[0].get("section_title"),
                "chunk_id": retrieved_chunks[0].get("chunk_id")
            })
            verification_result["status"] = "ALL_VERIFIED"

        return {
            "query": query,
            "status": "SUCCESS",
            "answer": llm_response,
            "confidence": confidence,
            "is_accepted": True,
            "cited_sections": verified_sections,
            "citation_verification": verification_result,
            "retrieved_chunks": retrieved_chunks,
            "routed_to_llm": True,
            "execution_time_sec": elapsed
        }
