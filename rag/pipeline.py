import shutil
import threading
from pathlib import Path
import re

from . import config
from .generator import generate
from .ingest import build_index
from .retriever import Retriever
from .verifier import verify

NOT_FOUND_MSG = "Not found in the documents."
_lock = threading.Lock()
_retriever = None


def get_retriever():
    global _retriever
    with _lock:
        if _retriever is None:
            if not (config.INDEX_DIR / "faiss.index").exists():
                build_index()
            _retriever = Retriever()
        return _retriever


def add_pdfs(paths):
    """Copy uploaded PDFs into data/pdfs, rebuild the index, reload the retriever."""
    global _retriever
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.copy(p, config.PDF_DIR / Path(p).name)
    with _lock:
        build_index()
        _retriever = Retriever()


def _confidence(top_score, llm, sim):
    norm_top = max(0.0, min(1.0, (top_score - 0.3) / 0.5))
    llm_ratio = llm["supported"] / llm["total"] if llm["total"] else 0.0
    sim_ratio = sim["passed"] / sim["total"] if sim["total"] else 0.0
    value = 0.4 * norm_top + 0.3 * llm_ratio + 0.3 * sim_ratio
    return value, ("High" if value >= 0.75 else "Medium" if value >= 0.5 else "Low")


def ask(question, hybrid=None, k=None):
    hits = get_retriever().search(question, k=k, hybrid=hybrid)
    top = max((h["score"] for h in hits), default=0.0)

    base = {"question": question, "sources": hits, "top_score": top, "cited": [],
            "label": None, "confidence": None, "details": None}

    # Layer 1 decline: retrieval score gate (no LLM call)
    if not hits or top < config.MIN_RETRIEVAL_SCORE:
        return {**base, "status": "not_found", "answer": NOT_FOUND_MSG}

    gen = generate(question, hits)
    # Layer 2 decline: LLM says the context does not contain the answer
    if gen["not_found"]:
        return {**base, "status": "not_found", "answer": NOT_FOUND_MSG}

    ver = verify(gen["answer"], hits)
    conf_value, conf_label = _confidence(top, ver["llm"], ver["sim"])
    lab = {h["rank"]: h["label"] for h in hits}
    shown = re.sub(
        r"\[(\d+)\]",
        lambda m: f"[{lab[int(m.group(1))]}]" if int(m.group(1)) in lab else m.group(0),
        gen["answer"],
    )
    return {**base, "status": "answered", "answer": shown, "cited": gen["cited"],
            "label": ver["label"], "confidence": f"{conf_label} ({conf_value:.2f})", "details": ver}
