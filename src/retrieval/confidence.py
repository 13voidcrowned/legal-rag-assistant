"""
confidence.py - Calibrated confidence scorer and hallucination guard.
Incorporates:
- Score-margin checks between top retrieval candidates
- Separate calibrated thresholds per Bare Act and query type
- Calibrated posterior probabilities trained on validation benchmark
- Abstention gating when top retrieved statutory sections disagree
"""

import math
from typing import Dict, Any, List, Optional


# Calibrated logistic regression parameters from empirical validation set
CALIBRATION_WEIGHTS = [2.2141, 0.2786, 1.9828]  # [top_score, margin, mean_top_k]
CALIBRATION_INTERCEPT = -0.9591

# Calibrated base thresholds by jurisdiction / bare act
ACT_THRESHOLDS = {
    "information technology act, 2000": 0.52,
    "bharatiya nyaya sanhita, 2023": 0.56,
}

# Modifiers by legal inquiry type
QUERY_TYPE_MODIFIERS = {
    "PENALTY": -0.02,     # High-precision statutory penalties (e.g. "punishment for theft")
    "DEFINITION": 0.00,  # Standard statutory definition threshold
    "PROCEDURAL": +0.02, # Procedural powers require tighter contextual match
    "GENERAL": 0.00
}


def classify_query_type(query: Optional[str]) -> str:
    """Classifies user inquiry into legal query types based on statutory intent."""
    if not query:
        return "GENERAL"
    q = query.lower()
    if any(k in q for k in ["punishment", "penalty", "fine", "imprisonment", "liable", "sentence", "convict"]):
        return "PENALTY"
    if any(k in q for k in ["what constitutes", "definition", "defined", "meaning of", "what is", "means"]):
        return "DEFINITION"
    if any(k in q for k in ["procedure", "powers", "police", "arrest", "cognizable", "bailable", "warrant", "appeal", "jurisdiction", "compensation"]):
        return "PROCEDURAL"
    return "GENERAL"


def calculate_calibrated_probability(top_score: float, margin: float, mean_top_k: float) -> float:
    """Computes calibrated probability P(Relevant | retrieval features) via logistic sigmoid."""
    z = (
        CALIBRATION_WEIGHTS[0] * top_score +
        CALIBRATION_WEIGHTS[1] * margin +
        CALIBRATION_WEIGHTS[2] * mean_top_k +
        CALIBRATION_INTERCEPT
    )
    # Clip exponent to prevent overflow
    clipped_z = max(-30.0, min(30.0, z))
    prob = 1.0 / (1.0 + math.exp(-clipped_z))
    return round(float(prob), 4)


class ConfidenceScorer:
    """
    Evaluates retrieval similarity scores against a calibrated threshold.
    Guards against hallucination by rejecting out-of-domain queries, evaluating
    candidate margins, calculating calibrated probabilities, and abstaining on section conflict.
    """

    def __init__(
        self,
        default_threshold: float = 0.55,
        high_threshold: float = 0.70,
        margin_abstain_threshold: float = 0.025
    ):
        self.default_threshold = default_threshold
        self.high_threshold = high_threshold
        self.margin_abstain_threshold = margin_abstain_threshold

    def get_calibrated_threshold(
        self,
        act_name: Optional[str] = None,
        query: Optional[str] = None,
        custom_threshold: Optional[float] = None
    ) -> float:
        """Determines calibrated threshold based on Act and query type."""
        if custom_threshold is not None:
            return float(custom_threshold)

        base_th = self.default_threshold
        if act_name:
            act_lower = act_name.lower()
            for known_act, act_th in ACT_THRESHOLDS.items():
                if known_act in act_lower or act_lower in known_act:
                    base_th = act_th
                    break

        q_type = classify_query_type(query)
        modifier = QUERY_TYPE_MODIFIERS.get(q_type, 0.0)
        calibrated = round(max(0.40, min(0.85, base_th + modifier)), 2)
        return calibrated

    def check_section_disagreement(self, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Checks whether the top candidate chunks exhibit disagreement / conflict
        (e.g., competing acts or divergent legal sections with near-identical scores).
        """
        if len(retrieved_chunks) < 2:
            return {"disagreement": False, "reason": None}

        top1 = retrieved_chunks[0]
        top2 = retrieved_chunks[1]

        score1 = float(top1.get("score", 0.0))
        score2 = float(top2.get("score", 0.0))
        margin = score1 - score2

        # If top score is overwhelmingly definitive (>= high_threshold), no abstention needed
        if score1 >= self.high_threshold:
            return {"disagreement": False, "reason": None}

        # Check 1: Competing Acts with negligible score margin
        act1 = top1.get("act_name", "").strip().lower()
        act2 = top2.get("act_name", "").strip().lower()
        if act1 and act2 and act1 != act2 and margin < (self.margin_abstain_threshold * 1.5):
            return {
                "disagreement": True,
                "reason": (
                    f"Cross-statute conflict: Top candidates originate from conflicting Acts "
                    f"('{top1.get('act_name')}' vs '{top2.get('act_name')}') with score margin {margin:.3f} "
                    f"below threshold."
                ),
                "conflicting_sections": [
                    f"{top1.get('act_name')} - {top1.get('section_number')}",
                    f"{top2.get('act_name')} - {top2.get('section_number')}"
                ]
            }

        # Check 2: Divergent section numbers in the same act with tight margin
        sec1 = top1.get("section_number", "").strip().upper()
        sec2 = top2.get("section_number", "").strip().upper()
        # Disagree if different sections and neither is a direct subsection/parent of the other
        if sec1 and sec2 and sec1 != sec2 and not (sec1.startswith(sec2) or sec2.startswith(sec1)):
            if margin < self.margin_abstain_threshold:
                return {
                    "disagreement": True,
                    "reason": (
                        f"Statutory ambiguity: Top candidates reference disparate sections "
                        f"({sec1} vs {sec2}) with narrow score margin {margin:.3f}."
                    ),
                    "conflicting_sections": [sec1, sec2]
                }

        return {"disagreement": False, "reason": None}

    def evaluate(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        custom_threshold: Optional[float] = None,
        query: Optional[str] = None,
        act_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluates retrieval scores and candidate distribution.
        Determines calibrated routing and abstention decisions.
        """
        # Determine act context from chunks or filter
        act_context = act_filter
        if not act_context and retrieved_chunks:
            act_context = retrieved_chunks[0].get("act_name")

        query_type = classify_query_type(query)
        threshold = self.get_calibrated_threshold(
            act_name=act_context,
            query=query,
            custom_threshold=custom_threshold
        )

        if not retrieved_chunks:
            return {
                "score": 0.0,
                "score_margin": 0.0,
                "calibrated_probability": 0.0,
                "threshold": threshold,
                "query_type": query_type,
                "status": "LOW",
                "badge_label": "NOT FOUND / REJECTED",
                "badge_color": "red",
                "badge_css": "bg-red-500",
                "is_accepted": False,
                "disagreement_detected": False,
                "message": (
                    "No relevant legal sections were retrieved. "
                    "The query cannot be answered based on the ingested legal documents."
                )
            }

        top_score = float(retrieved_chunks[0].get("score", 0.0))
        second_score = float(retrieved_chunks[1].get("score", 0.0)) if len(retrieved_chunks) > 1 else top_score
        margin = round(top_score - second_score, 4)
        mean_top_k = round(sum(float(c.get("score", 0.0)) for c in retrieved_chunks) / len(retrieved_chunks), 4)
        
        calibrated_prob = calculate_calibrated_probability(top_score, margin, mean_top_k)

        # Check for section disagreement & potential abstention
        disagreement_info = self.check_section_disagreement(retrieved_chunks)

        if disagreement_info["disagreement"]:
            return {
                "score": round(top_score, 4),
                "score_margin": margin,
                "calibrated_probability": calibrated_prob,
                "threshold": threshold,
                "query_type": query_type,
                "status": "ABSTAIN",
                "badge_label": f"ABSTAIN / DISAGREEMENT (Margin: {margin:.2f})",
                "badge_color": "amber",
                "badge_css": "bg-amber-500",
                "is_accepted": False,
                "disagreement_detected": True,
                "abstention_reason": disagreement_info["reason"],
                "message": (
                    f"Retrieved statutory sections show disagreement or conflict: {disagreement_info['reason']} "
                    f"To prevent hallucination and legal misattribution, the assistant abstains from synthesis."
                )
            }

        if top_score >= self.high_threshold:
            status = "HIGH"
            badge_label = f"HIGH CONFIDENCE ({top_score:.2f} | P={calibrated_prob:.2f})"
            badge_color = "green"
            is_accepted = True
            message = "High semantic confidence match in legal corpus. Answer grounded in context."
        elif top_score >= threshold:
            status = "MODERATE"
            badge_label = f"MODERATE CONFIDENCE ({top_score:.2f} | P={calibrated_prob:.2f})"
            badge_color = "amber"
            is_accepted = True
            message = "Moderate confidence match in legal corpus. Answer grounded in context."
        else:
            status = "LOW"
            badge_label = f"LOW CONFIDENCE / REJECTED ({top_score:.2f})"
            badge_color = "red"
            is_accepted = False
            message = (
                f"Top retrieval similarity score ({top_score:.3f}) falls below the calibrated "
                f"confidence threshold ({threshold:.2f}). To prevent hallucination, the query "
                f"is marked as 'Not found in document' and generation is suppressed."
            )

        return {
            "score": round(top_score, 4),
            "score_margin": margin,
            "calibrated_probability": calibrated_prob,
            "threshold": threshold,
            "query_type": query_type,
            "status": status,
            "badge_label": badge_label,
            "badge_color": badge_color,
            "badge_css": f"bg-{badge_color}-500",
            "is_accepted": is_accepted,
            "disagreement_detected": False,
            "message": message
        }
