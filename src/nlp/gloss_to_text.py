"""
Stage: Sign Sequence -> Text.

Converts a sequence of recognized LSA64 gloss labels (raw, per-window model
predictions — e.g. ["Water", "Food", "Where"]) into a readable English
sentence. This module deliberately never modifies or hides the raw
predictions: callers keep both `raw_glosses` and the output of
`glosses_to_sentence()` and display them side by side, per the requirement
to keep raw AI predictions visible separately from language-corrected text.

The approach is rule-based/template, not a learned language model: LSA64's
64-word vocabulary contains only isolated concept words (colors, family
terms, foods, common verbs, place names) with no grammatical markers
attached, so there is no gloss-to-grammar corpus to train a seq2seq
corrector on. Rule-based joining is the honest, non-fabricated choice here.
"""
from __future__ import annotations

import re

# Signs that most naturally read as questions when they appear.
QUESTION_WORDS = {"where"}

# Minimal glue words inserted between two consecutive noun-like glosses to
# make a readable phrase (kept intentionally small/conservative — inventing
# a full grammar would misrepresent glosses the model never predicted).
GLUE_AFTER = {
    "hungry": "for",
}


def _dedupe_consecutive(glosses: list[str]) -> list[str]:
    out = []
    for g in glosses:
        if not out or out[-1].lower() != g.lower():
            out.append(g)
    return out


def glosses_to_sentence(glosses: list[str]) -> str:
    """Join a list of recognized sign glosses into one readable sentence.

    Deterministic and side-effect-free so it is trivially unit-testable.
    """
    glosses = [g.strip() for g in glosses if g and g.strip()]
    if not glosses:
        return ""

    glosses = _dedupe_consecutive(glosses)

    words = []
    for i, g in enumerate(glosses):
        words.append(g.lower())
        if g.lower() in GLUE_AFTER and i < len(glosses) - 1:
            words.append(GLUE_AFTER[g.lower()])

    sentence = " ".join(words)
    sentence = sentence[0].upper() + sentence[1:]

    is_question = glosses[0].lower() in QUESTION_WORDS
    sentence += "?" if is_question else "."
    return sentence


def format_raw_prediction_log(timed_glosses: list[dict]) -> list[dict]:
    """Pass-through formatter kept separate from sentence building so the UI
    can render the untouched, timestamped raw model output next to the
    corrected sentence (required: raw predictions visible separately)."""
    return [
        {
            "sign": tg["sign"],
            "confidence": round(float(tg["confidence"]), 4),
            "start_frame": tg.get("start_frame"),
            "end_frame": tg.get("end_frame"),
        }
        for tg in timed_glosses
    ]
