"""
prompts.py - Prompt templates for grounded legal citation and answer generation.
"""

from typing import List, Dict, Any

LEGAL_SYSTEM_PROMPT = """You are an expert Indian Legal Document Assistant. Your role is to provide accurate, grounded answers to legal queries strictly using the provided legal bare act excerpts.

Rules you MUST strictly obey:
1. ONLY answer using the facts, definitions, and provisions explicitly stated in the Provided Context below. Do NOT make up external case law or speculative interpretations.
2. CITATION REQUIREMENT: You MUST explicitly cite the relevant Section Number (e.g., "Section 66", "Section 43") and the Act Name (e.g., "Information Technology Act, 2000" or "Bharatiya Nyaya Sanhita, 2023") in your response.
3. If the provided context does not contain the answer, say "The provided legal excerpts do not contain sufficient information to answer this query."
4. Structure your response clearly:
   - **Summary of Legal Provision**
   - **Governing Section & Act**: (Explicit citation)
   - **Key Requirements / Offences**
   - **Punishment / Penalty** (if specified)
"""


def format_rag_prompt(query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
    """
    Constructs a structured prompt combining the user query and retrieved legal chunks.
    """
    context_blocks = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        act = chunk.get("act_name", "Legal Act")
        sec_num = chunk.get("section_number", f"Section {idx}")
        sec_title = chunk.get("section_title", "")
        body = chunk.get("raw_body", chunk.get("content", ""))
        
        block = (
            f"--- [EXCERPT {idx}] ---\n"
            f"Act: {act}\n"
            f"Section: {sec_num} ({sec_title})\n"
            f"Provisions:\n{body}\n"
        )
        context_blocks.append(block)

    joined_context = "\n".join(context_blocks)

    user_prompt = f"""### User Question:
{query}

### Provided Legal Context:
{joined_context}

Please provide a precise, grounded answer adhering to the legal assistant rules. Include explicit section citations."""
    return user_prompt
