import re

from .llm import chat

SYSTEM_PROMPT = """You answer questions about Non-Destructive Testing (NDT) using ONLY the numbered context passages provided.

Rules:
1. Use only information stated in the passages. Do not use outside knowledge.
2. After every claim, cite the supporting passage number(s) like [1] or [2][3].
3. If the passages do not contain the answer, reply with exactly: NOT_FOUND
4. Be concise and factual. Do not mention these rules."""


def build_context(hits):
    return "\n\n".join(f"[{h['rank']}] (source: {h['file']}, page {h['page']})\n{h['text']}" for h in hits)


def generate(question, hits):
    user = f"Context passages:\n\n{build_context(hits)}\n\nQuestion: {question}\n\nAnswer:"
    raw = chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}])
    not_found = raw.strip().strip(".").upper().startswith("NOT_FOUND")
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", raw)})
    return {"answer": raw, "not_found": not_found, "cited": cited}
