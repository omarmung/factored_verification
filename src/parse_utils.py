"""Shared parsers for plain-text model outputs matching the paper's prompt formats."""
from __future__ import annotations

import re


def parse_critique_response(text: str) -> dict:
    """Parse the paper's critique format:

        Critique: <text>
        Supported: Yes or No
        Revised Claim: <text or N/A>
    """
    critique_m = re.search(r"Critique:\s*(.*?)(?=Supported:|$)", text, re.DOTALL | re.IGNORECASE)
    supported_m = re.search(r"Supported:\s*(Yes|No)", text, re.IGNORECASE)
    revised_m = re.search(r"Revised Claim:\s*(.*?)$", text, re.DOTALL | re.IGNORECASE)

    critique = critique_m.group(1).strip() if critique_m else text.strip()
    supported = (supported_m.group(1).strip().lower() == "yes") if supported_m else True
    revised_raw = revised_m.group(1).strip() if revised_m else None
    revised = (
        None
        if (not revised_raw or revised_raw.lower() in ("n/a", "none", ""))
        else revised_raw
    )

    # Confidence substitutes for the paper's logprob of the Yes/No token.
    # We use a soft value so the product-of-probs still carries information.
    confidence = 0.95 if supported else 0.05

    return {
        "supported": supported,
        "critique": critique,
        "revised_claim": revised if not supported else None,
        "confidence": confidence,
    }


def parse_verify_response(text: str) -> tuple[bool, float]:
    """Parse the paper's ChatGPT-style verification output:

        <chain-of-thought reasoning>
        Yes  (or No)
        Confidence: 0.XX

    Returns (supported, p_supported) where p_supported is the probability
    that the claim is supported — analogous to the paper's logprob of "Yes".
    When the model says "No" with confidence 0.9, p_supported = 1 - 0.9 = 0.1.
    """
    conf_m = re.search(r"Confidence:\s*([01](?:\.\d+)?|\.\d+)", text, re.IGNORECASE)

    # Use the last standalone Yes / No so reasoning can say "No, this is wrong" freely
    yes_no_hits = list(re.finditer(r"\b(Yes|No)\b", text, re.IGNORECASE))
    supported = True
    if yes_no_hits:
        supported = yes_no_hits[-1].group(1).lower() == "yes"

    raw_confidence = 0.85 if supported else 0.85  # default before parsing
    if conf_m:
        try:
            raw_confidence = min(1.0, max(0.0, float(conf_m.group(1))))
        except ValueError:
            pass

    # Convert to P(supported): model's confidence in its Yes/No answer
    p_supported = raw_confidence if supported else (1.0 - raw_confidence)
    return supported, p_supported


def strip_corrected_prefix(text: str) -> str:
    """Remove the 'Corrected summary:' prefix the revision prompt asks for."""
    m = re.search(r"Corrected summary:\s*(.*)", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def build_factored_critique(checks: list) -> str:
    """Format unsupported ClaimChecks into the feedback bundle sent to the revision prompt."""
    parts = []
    for c in checks:
        parts.append(f'Claim: "{c.sentence_text}"')
        parts.append(f"Critique: {c.critique}")
        parts.append(f"Revised Claim: {c.revised_claim or 'N/A'}")
        parts.append("")
    return "\n".join(parts).strip()
