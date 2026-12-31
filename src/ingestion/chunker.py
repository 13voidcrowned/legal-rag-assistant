"""
chunker.py - Section-aware chunking for Indian Legal Bare Acts.
Extracts distinct sections with metadata and applies recursive character splitting for oversized sections.
"""

import re
from typing import List, Dict, Any, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter


class LegalSectionChunker:
    """
    Splits Indian Bare Act documents at section boundaries while preserving legal semantics,
    section numbers, titles, and act metadata.
    """

    def __init__(
        self,
        max_chunk_chars: int = 1800,
        chunk_overlap_chars: int = 200
    ):
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self.fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_chars,
            chunk_overlap=chunk_overlap_chars,
            separators=["\n\n", "\n", "(1)", "(2)", "(3)", "(a)", "(b)", "(c)", "; ", ". ", " "]
        )

        # Regex for section boundary detection in Indian bare acts:
        # Matches formats like:
        # "\n43. Penalty and compensation..."
        # "\n66A. Punishment for sending..."
        # "\nSection 43. Penalty..."
        self.section_pattern = re.compile(
            r"(?:^|\n)(?:Section\s+)?([0-9]{1,4}[A-Z]?)\.\s+([A-Z][^\n.—:\(\)]+?)(?:[.—:]+|\s*––|\s*—)\s*",
            re.MULTILINE
        )

    def parse_sections(self, extracted_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Parses extracted PDF pages into section units.
        """
        act_name = extracted_data.get("act_name", "Unknown Act")
        pages = extracted_data.get("pages", [])
        
        # Build unified stream with page boundary tracking
        stream_chunks = []
        for p in pages:
            stream_chunks.append((p["page_num"], p["text"]))

        # Join full text while keeping track of page offsets
        full_text = ""
        page_offsets = []  # list of (start_char, end_char, page_num)
        curr_offset = 0
        
        for page_num, ptext in stream_chunks:
            start = curr_offset
            full_text += ptext + "\n\n"
            curr_offset = len(full_text)
            page_offsets.append((start, curr_offset, page_num))

        # Find all section headers
        matches = list(self.section_pattern.finditer(full_text))
        
        sections = []
        if not matches:
            # Fallback if no regex sections found: chunk entire document
            fallback_subchunks = self.fallback_splitter.split_text(full_text)
            for idx, schunk in enumerate(fallback_subchunks):
                sections.append({
                    "act_name": act_name,
                    "section_number": "General",
                    "section_title": "Provisions",
                    "text": schunk,
                    "page_start": 1,
                    "page_end": len(pages),
                    "is_subchunk": True,
                    "part_index": idx + 1
                })
            return self._finalize_chunks(sections, act_name)

        # Process each section between matches
        for i, match in enumerate(matches):
            sec_num = match.group(1).strip()
            sec_title = match.group(2).strip()
            sec_start = match.start()
            
            # Next section starts where next match begins, or end of text
            if i + 1 < len(matches):
                sec_end = matches[i + 1].start()
            else:
                sec_end = len(full_text)

            sec_content = full_text[sec_start:sec_end].strip()

            # Find page range for this section
            sec_pages = []
            for p_start, p_end, p_num in page_offsets:
                if not (sec_end <= p_start or sec_start >= p_end):
                    sec_pages.append(p_num)
            
            p_start = min(sec_pages) if sec_pages else 1
            p_end = max(sec_pages) if sec_pages else p_start

            # If section content is within max size, keep as single chunk
            if len(sec_content) <= self.max_chunk_chars:
                sections.append({
                    "act_name": act_name,
                    "section_number": f"Section {sec_num}",
                    "section_title": sec_title,
                    "text": sec_content,
                    "page_start": p_start,
                    "page_end": p_end,
                    "is_subchunk": False,
                    "part_index": 1,
                    "total_parts": 1
                })
            else:
                # Oversized section (e.g. definitions or long penalty tables) -> split
                sub_texts = self.fallback_splitter.split_text(sec_content)
                for part_idx, sub_t in enumerate(sub_texts):
                    sections.append({
                        "act_name": act_name,
                        "section_number": f"Section {sec_num}",
                        "section_title": sec_title,
                        "text": sub_t,
                        "page_start": p_start,
                        "page_end": p_end,
                        "is_subchunk": True,
                        "part_index": part_idx + 1,
                        "total_parts": len(sub_texts)
                    })

        return self._finalize_chunks(sections, act_name)

    def _finalize_chunks(self, raw_sections: List[Dict[str, Any]], act_name: str) -> List[Dict[str, Any]]:
        """
        Formats each section into an indexed chunk with an enriched legal context header.
        """
        final_chunks = []
        act_slug = re.sub(r"[^A-Za-z0-9]", "_", act_name)[:12].strip("_")

        for idx, sec in enumerate(raw_sections):
            sec_num = sec["section_number"]
            sec_title = sec["section_title"]
            body = sec["text"]
            part_str = f" (Part {sec.get('part_index', 1)}/{sec.get('total_parts', 1)})" if sec.get("is_subchunk") else ""
            
            # Enriched contextual representation for embedding
            context_header = f"[{act_name} | {sec_num}: {sec_title}{part_str}]"
            enriched_text = f"{context_header}\n{body}"

            clean_sec_slug = re.sub(r"[^A-Za-z0-9]", "_", sec_num).strip("_")
            chunk_id = f"{act_slug}_{clean_sec_slug}_{idx+1}"

            final_chunks.append({
                "chunk_id": chunk_id,
                "act_name": act_name,
                "section_number": sec_num,
                "section_title": sec_title,
                "page_start": sec.get("page_start", 1),
                "page_end": sec.get("page_end", 1),
                "is_subchunk": sec.get("is_subchunk", False),
                "part_index": sec.get("part_index", 1),
                "total_parts": sec.get("total_parts", 1),
                "content": enriched_text,
                "raw_body": body,
                "char_length": len(enriched_text)
            })

        return final_chunks
