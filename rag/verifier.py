"""Two-layer check: (1) LLM claim verification, (2) sentence-to-chunk similarity."""
import json
import re

import numpy as np

from . import config
from .embedder import embed_docs
from .llm import chat

VERIFY_PROMPT = """You are a strict fact-checker. Split the ANSWER into individual factual claims and judge each one against the CONTEXT.
A claim is supported only if the context explicitly states it or directly implies it.
Return ONLY JSON in this form: {"claims":[{"claim":"...","supported":true}]}"""


def _strip_citations(text):
    return re.sub(r"\[\d+\]", "", text).strip()


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", _strip_citations(text))
    return [p.strip() for p in parts if len(p.strip()) > 15]


def llm_check(answer, hits):
    context = "\n\n".join(f"[{h['rank']}] {h['text']}" for h in hits)
    raw = chat(
        [
            {"role": "system", "content": VERIFY_PROMPT},
            {"role": "user", "content": f"CONTEXT:\n{context}\n\nANSWER:\n{_strip_citations(answer)}"},
        ],
        temperature=0.0,
    )
    try:
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        claims = data["claims"]
        total = len(claims)
        supported = sum(1 for c in claims if c.get("supported") is True)
        unsupported = [c.get("claim", "") for c in claims if c.get("supported") is not True]
        return {"ok": total > 0 and supported == total, "supported": supported, "total": total,
                "unsupported": unsupported}
    except Exception:
        return {"ok": False, "supported": 0, "total": 0, "unsupported": ["Verifier output could not be parsed"]}


def similarity_check(answer, hits):
    sents = _sentences(answer)
    if not sents:
        return {"ok": False, "weak": [], "passed": 0, "total": 0}
    sv = embed_docs(sents)
    cv = embed_docs([h["text"] for h in hits])
    best = (sv @ cv.T).max(axis=1)
    weak = [s for s, b in zip(sents, best) if b < config.SENT_SIM_THRESHOLD]
    return {"ok": not weak, "weak": weak, "passed": len(sents) - len(weak), "total": len(sents),
            "min_sim": float(np.min(best))}


def verify(answer, hits):
    llm = llm_check(answer, hits)
    sim = similarity_check(answer, hits)
    supported = llm["ok"] and sim["ok"]
    return {"label": "Supported" if supported else "Not fully supported", "llm": llm, "sim": sim}
