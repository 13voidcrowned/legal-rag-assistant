"""
test_pipeline.py - Automated Unit and Integration Tests for Legal RAG.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ingestion.chunker import LegalSectionChunker
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.confidence import ConfidenceScorer
from src.generation.prompts import format_rag_prompt
from src.generation.rag_chain import LegalRAGChain


class TestLegalRAGPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.index_dir = "data/index"
        cls.dense_retriever = DenseRetriever(index_dir=cls.index_dir)
        cls.bm25_retriever = BM25Retriever(index_dir=cls.index_dir)
        cls.scorer = ConfidenceScorer(default_threshold=0.55)

    def test_01_chunker_section_regex(self):
        """Test that section regex parses bare act section patterns."""
        chunker = LegalSectionChunker()
        mock_data = {
            "act_name": "Information Technology Act, 2000",
            "pages": [
                {
                    "page_num": 1,
                    "text": (
                        "66. Computer related offences.—If any person, dishonestly or fraudulently does any act...\n\n"
                        "66C. Punishment for identity theft.—Whoever, fraudulently or dishonestly make use of the electronic signature..."
                    )
                }
            ]
        }
        chunks = chunker.parse_sections(mock_data)
        self.assertGreaterEqual(len(chunks), 2)
        sec_nums = [c["section_number"] for c in chunks]
        self.assertIn("Section 66", sec_nums)
        self.assertIn("Section 66C", sec_nums)

    def test_02_dense_retrieval_bounds(self):
        """Test that dense retrieval returns top_k results with normalized cosine scores."""
        results = self.dense_retriever.retrieve("punishment for identity theft", top_k=3)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIn("score", r)
            self.assertIn("section_number", r)
            self.assertIn("act_name", r)
            # Cosine similarity must be between -1.0 and 1.0
            self.assertGreaterEqual(r["score"], -1.0)
            self.assertLessEqual(r["score"], 1.0)

    def test_03_bm25_retrieval(self):
        """Test BM25 keyword retrieval returns results."""
        results = self.bm25_retriever.retrieve("hacking computer system", top_k=3)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIn("score", r)
            self.assertIn("section_number", r)

    def test_04_confidence_scoring_calibration(self):
        """Test confidence scorer partitions scores correctly."""
        # High confidence
        res_high = [{"score": 0.82}]
        eval_high = self.scorer.evaluate(res_high)
        self.assertEqual(eval_high["status"], "HIGH")
        self.assertTrue(eval_high["is_accepted"])
        self.assertEqual(eval_high["badge_color"], "green")

        # Moderate confidence
        res_mod = [{"score": 0.62}]
        eval_mod = self.scorer.evaluate(res_mod)
        self.assertEqual(eval_mod["status"], "MODERATE")
        self.assertTrue(eval_mod["is_accepted"])
        self.assertEqual(eval_mod["badge_color"], "amber")

        # Low confidence (below 0.55 default threshold)
        res_low = [{"score": 0.35}]
        eval_low = self.scorer.evaluate(res_low)
        self.assertEqual(eval_low["status"], "LOW")
        self.assertFalse(eval_low["is_accepted"])
        self.assertEqual(eval_low["badge_color"], "red")

    def test_05_prompt_formatting(self):
        """Test prompt formatting includes context and citations."""
        mock_chunks = [
            {
                "act_name": "Information Technology Act, 2000",
                "section_number": "Section 66D",
                "section_title": "Cheating by personation",
                "raw_body": "Whoever by means for any communication device..."
            }
        ]
        prompt = format_rag_prompt("What is penalty for cheating?", mock_chunks)
        self.assertIn("Section 66D", prompt)
        self.assertIn("Information Technology Act, 2000", prompt)

    def test_06_citation_extraction(self):
        """Test citation extraction from generated text."""
        chain = LegalRAGChain(index_dir=self.index_dir, llm_provider="ollama")
        sample_answer = "Under Section 66C and Section 66D of the IT Act, penalties are imposed."
        citations = chain.extract_section_citations(sample_answer)
        self.assertIn("Section 66C", citations)
        self.assertIn("Section 66D", citations)

    def test_07_rag_chain_llm_failure_handling(self):
        """Test that LLM generation failures return explicit ERROR status and do not present failed output as accepted."""
        chain = LegalRAGChain(index_dir=self.index_dir, llm_provider="ollama")

        # Mock failing LLM client
        class FailingLLMClient:
            def generate(self, system_prompt, user_prompt, temperature=0.1):
                raise RuntimeError("Connection refused: local LLM daemon offline.")

        result = chain.run(
            query="What is the punishment for identity theft?",
            top_k=3,
            llm_client=FailingLLMClient()
        )

        self.assertEqual(result["status"], "ERROR")
        self.assertFalse(result["is_accepted"])
        self.assertIsNone(result["answer"])
        self.assertEqual(result["cited_sections"], [])
        self.assertIn("Connection refused", result["error"])
        self.assertTrue(result["routed_to_llm"])
        # Retrieved chunks should still be accessible for diagnostic inspection
        self.assertGreater(len(result["retrieved_chunks"]), 0)

    def test_08_citation_verification(self):
        """Test that citations are verified against both section number and Act name in retrieved metadata."""
        chain = LegalRAGChain(index_dir=self.index_dir, llm_provider="ollama")
        mock_chunks = [
            {
                "act_name": "Information Technology Act, 2000",
                "section_number": "Section 66C",
                "section_title": "Punishment for identity theft",
                "chunk_id": "IT_Act_p20_c01"
            },
            {
                "act_name": "Information Technology Act, 2000",
                "section_number": "Section 66D",
                "section_title": "Cheating by personation",
                "chunk_id": "IT_Act_p20_c02"
            }
        ]

        # Case A: Valid citations matching retrieved metadata
        text_valid = "According to Section 66C and Section 66D of the Information Technology Act, offenders are penalized."
        v_res = chain.verify_citations(text_valid, mock_chunks)
        self.assertEqual(v_res["status"], "ALL_VERIFIED")
        self.assertFalse(v_res["has_hallucinated_citations"])
        verified_sec = [v["section_number"] for v in v_res["verified_citations"]]
        self.assertIn("Section 66C", verified_sec)
        self.assertIn("Section 66D", verified_sec)

        # Case B: Hallucinated section not in retrieved context
        text_hallucinated = "Under Section 66C and Section 999 of the IT Act, penalty applies."
        v_res_hallucinated = chain.verify_citations(text_hallucinated, mock_chunks)
        self.assertTrue(v_res_hallucinated["has_hallucinated_citations"])
        self.assertEqual(v_res_hallucinated["status"], "PARTIALLY_VERIFIED")
        unverified_sec = [u["section_number"] for u in v_res_hallucinated["unverified_citations"]]
        self.assertIn("Section 999", unverified_sec)

        # Case C: Act mismatch (valid section number but cited under wrong Act)
        text_act_mismatch = "Section 66C of Bharatiya Nyaya Sanhita outlines penalties."
        v_res_mismatch = chain.verify_citations(text_act_mismatch, mock_chunks)
        self.assertTrue(v_res_mismatch["has_hallucinated_citations"])
        unverified_mismatch = [u["section_number"] for u in v_res_mismatch["unverified_citations"]]
        self.assertIn("Section 66C", unverified_mismatch)

    def test_09_confidence_scoring_robustness(self):
        """Test score margins, separate thresholds by act/query type, calibrated probabilities, and abstention."""
        scorer = ConfidenceScorer(default_threshold=0.55)

        # 1. Separate thresholds per act and query type
        th_it_penalty = scorer.get_calibrated_threshold(
            act_name="Information Technology Act, 2000",
            query="What is the penalty for hacking?"
        )
        th_bns_procedural = scorer.get_calibrated_threshold(
            act_name="Bharatiya Nyaya Sanhita, 2023",
            query="What is the police procedure for arrest?"
        )
        # Penalty query for IT Act should have calibrated lower threshold than procedural BNS query
        self.assertLess(th_it_penalty, th_bns_procedural)

        # 2. Score margin and calibrated probability calculation
        chunks = [
            {"score": 0.78, "section_number": "Section 66", "act_name": "Information Technology Act, 2000"},
            {"score": 0.55, "section_number": "Section 43", "act_name": "Information Technology Act, 2000"},
            {"score": 0.40, "section_number": "Section 65", "act_name": "Information Technology Act, 2000"}
        ]
        eval_res = scorer.evaluate(chunks, query="What is the punishment for hacking?")
        self.assertIn("score_margin", eval_res)
        self.assertEqual(eval_res["score_margin"], 0.23)
        self.assertIn("calibrated_probability", eval_res)
        self.assertGreaterEqual(eval_res["calibrated_probability"], 0.0)
        self.assertLessEqual(eval_res["calibrated_probability"], 1.0)
        self.assertEqual(eval_res["status"], "HIGH")
        self.assertTrue(eval_res["is_accepted"])

        # 3. Abstention when top retrieved sections disagree with narrow margin
        conflicting_chunks = [
            {"score": 0.610, "section_number": "Section 303", "act_name": "Bharatiya Nyaya Sanhita, 2023"},
            {"score": 0.605, "section_number": "Section 66", "act_name": "Information Technology Act, 2000"}
        ]
        eval_conflict = scorer.evaluate(conflicting_chunks, query="What is penalty for online theft?")
        self.assertEqual(eval_conflict["status"], "ABSTAIN")
        self.assertFalse(eval_conflict["is_accepted"])
        self.assertTrue(eval_conflict["disagreement_detected"])
        self.assertIn("abstention_reason", eval_conflict)

    def test_10_index_compatibility_validation(self):
        """Test that DenseRetriever validates index manifest, model name, dimension, and corpus count."""
        from src.retrieval.dense_retriever import IndexCompatibilityError

        # Case A: Valid index directory loads successfully
        retriever = DenseRetriever(index_dir=self.index_dir, embedding_model_name="all-MiniLM-L6-v2")
        manifest = retriever.get_manifest_info()
        self.assertEqual(manifest["embedding_model"], "all-MiniLM-L6-v2")
        self.assertEqual(manifest["dimension"], 384)
        self.assertEqual(manifest["total_chunks"], len(retriever.metadata))

        # Case B: Incompatible model name triggers IndexCompatibilityError
        with self.assertRaises(IndexCompatibilityError):
            DenseRetriever(index_dir=self.index_dir, embedding_model_name="paraphrase-MiniLM-L3-v2")

        # Case C: Missing manifest triggers IndexCompatibilityError
        import tempfile
        import shutil
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Copy faiss index and metadata but omit manifest
            shutil.copy(os.path.join(self.index_dir, "faiss_index.bin"), os.path.join(tmp_dir, "faiss_index.bin"))
            shutil.copy(os.path.join(self.index_dir, "chunks_metadata.json"), os.path.join(tmp_dir, "chunks_metadata.json"))
            with self.assertRaises(IndexCompatibilityError):
                DenseRetriever(index_dir=tmp_dir, embedding_model_name="all-MiniLM-L6-v2")

    def test_11_web_api_security(self):
        """Test web API security: secrets stripping, rate limiting, payload limits, and security headers."""
        from web.app import app, rate_limiter

        client = app.test_client()

        # 1. Security Headers on GET
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("X-Content-Type-Options", resp.headers)
        self.assertEqual(resp.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(resp.headers["X-Frame-Options"], "DENY")
        self.assertIn("Content-Security-Policy", resp.headers)
        csp = resp.headers["Content-Security-Policy"]
        self.assertIn("script-src 'self'", csp)
        self.assertNotIn("script-src 'self' 'unsafe-inline'", csp)

        # 2. Provider secret in request payload is stripped/ignored (not crashed or echoed)
        query_payload = {
            "query": "What is the penalty for identity theft?",
            "groq_api_key": "gsk_malicious_injected_secret_key",
            "threshold": 0.55
        }
        resp_query = client.post("/api/query", json=query_payload)
        # Should process query without failing due to groq key, and never leak it
        self.assertIn(resp_query.status_code, [200, 401])
        if resp_query.status_code == 200:
            data = resp_query.get_json()
            self.assertNotIn("groq_api_key", str(data))

        # 3. Payload size limits: Payload exceeding 1MB triggers 413
        large_payload = {"query": "A" * (1024 * 1024 + 100)}
        resp_large = client.post("/api/query", json=large_payload)
        self.assertEqual(resp_large.status_code, 413)

        # 4. Input validation: Query exceeding 1000 characters triggers 400
        overlong_query = {"query": "A" * 1050}
        resp_overlong = client.post("/api/query", json=overlong_query)
        self.assertEqual(resp_overlong.status_code, 400)

        # 5. Rate limiting: Fast bursts trigger 429
        test_ip = "192.168.1.99"
        # Temporarily set max requests low to test rate limiter behavior
        original_max = rate_limiter.max_requests
        rate_limiter.max_requests = 3
        try:
            for _ in range(3):
                allowed, _ = rate_limiter.is_allowed(test_ip)
                self.assertTrue(allowed)
            blocked, retry_sec = rate_limiter.is_allowed(test_ip)
            self.assertFalse(blocked)
            self.assertGreater(retry_sec, 0)
        finally:
            rate_limiter.max_requests = original_max
            if test_ip in rate_limiter.requests:
                del rate_limiter.requests[test_ip]


if __name__ == "__main__":
    unittest.main()
