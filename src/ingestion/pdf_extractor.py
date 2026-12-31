"""
pdf_extractor.py - Extract and clean text from Indian Legal Bare Act PDFs using PyMuPDF.
"""

import os
import re
from typing import Dict, List, Any, Optional
import pymupdf


def detect_start_page(doc: pymupdf.Document) -> int:
    """
    Detect the page where the actual enactment begins,
    skipping the 'Arrangement of Sections' (Table of Contents).
    """
    total_pages = len(doc)
    # Search up to first 25 pages for enactment indicators
    max_search = min(25, total_pages)
    
    # Common enactment markers in Indian Bare Acts
    enactment_patterns = [
        re.compile(r"BE\s+it\s+enacted\s+by\s+Parliament", re.IGNORECASE),
        re.compile(r"CHAPTER\s+I\s*\n\s*PRELIMINARY\s*\n\s*1\.\s+Short\s+title", re.IGNORECASE),
        re.compile(r"\[\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,\s*\d{4}\.?\]", re.IGNORECASE), # Date of assent
        re.compile(r"An\s+Act\s+to\s+(?:consolidate\s+and\s+amend|provide\s+legal\s+recognition)", re.IGNORECASE)
    ]
    
    for page_idx in range(max_search):
        text = doc[page_idx].get_text()
        
        # Check if page is NOT an arrangement of sections page
        # If it contains "ARRANGEMENT OF SECTIONS" in header and has page < 3, continue
        if "ARRANGEMENT OF SECTIONS" in text and page_idx < 3:
            continue
            
        for pat in enactment_patterns:
            if pat.search(text):
                # Ensure it's not just a passing mention in the TOC
                if "SECTIONS" in text and page_idx < 10 and not any(p.search(text) for p in enactment_patterns[:2]):
                    continue
                return page_idx
                
    # Fallback to page 0 if no specific marker is found
    return 0


def clean_page_text(text: str) -> str:
    """
    Clean OCR/PDF extraction artifacts, unneeded headers/footers, and page numbers.
    """
    # Remove standalone page numbers at top or bottom
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    # Remove recurring footer patterns like "IndiaCode" or "[Act No. ...]"
    text = re.sub(r"^\s*IndiaCode\s*$", "", text, flags=re.MULTILINE)
    # Replace non-standard whitespace/dashes
    text = text.replace("\u2015", "—").replace("\u2013", "–").replace("\u2014", "—")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def extract_act_text(pdf_path: str, act_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Extracts text from a legal bare act PDF starting from the enacted body.
    
    Returns:
        Dict containing:
            - act_name: str
            - total_pages: int
            - start_page: int (1-indexed)
            - pages: List of {'page_num': int, 'text': str}
            - full_body_text: str
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    
    # Infer act name from filename if not provided
    if not act_name:
        base = os.path.splitext(os.path.basename(pdf_path))[0]
        if "IT_Act" in base:
            act_name = "Information Technology Act, 2000"
        elif "BNS" in base:
            act_name = "Bharatiya Nyaya Sanhita, 2023"
        elif "IPC" in base:
            act_name = "Indian Penal Code, 1860"
        else:
            act_name = base.replace("_", " ")

    start_idx = detect_start_page(doc)
    
    extracted_pages = []
    body_text_parts = []
    
    for page_idx in range(start_idx, total_pages):
        raw_text = doc[page_idx].get_text()
        cleaned = clean_page_text(raw_text)
        if cleaned:
            extracted_pages.append({
                "page_num": page_idx + 1,
                "text": cleaned
            })
            body_text_parts.append(f"\n[PAGE {page_idx + 1}]\n" + cleaned)
            
    doc.close()
    
    return {
        "act_name": act_name,
        "pdf_path": pdf_path,
        "total_pages": total_pages,
        "start_page": start_idx + 1,
        "pages": extracted_pages,
        "full_body_text": "\n".join(body_text_parts)
    }
