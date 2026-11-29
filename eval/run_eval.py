"""Usage:
  python eval/run_eval.py --scores    top retrieval score per question + suggested MIN_RETRIEVAL_SCORE (no LLM)
  python eval/run_eval.py --sweep     chunk size x top-k retrieval hit rate (no LLM)
  python eval/run_eval.py             full evaluation -> results.csv + results.md (many LLM calls, slow on CPU)
  python eval/run_eval.py --report    rebuild results.md from results.csv (after hand-correcting the 'correct' column)
"""
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import config, pipeline
from rag.ingest import build_index
from rag.llm import chat
from rag.retriever import Retriever

HERE = Path(__file__).resolve().parent


def load_questions():
    df = pd.read_csv(HERE / "questions.csv", encoding="utf-8-sig", dtype=str).fillna("")
    df = df[df["question"].str.strip() != ""]
    df = df[~df["question"].str.startswith("REPLACE")]  # ignore the template rows
    df["answerable"] = df["answerable"].str.strip().str.lower().isin(["yes", "true", "1"])
    df = df.reset_index(drop=True)
    n_yes, n_no = int(df.answerable.sum()), int((~df.answerable).sum())
    print(f"Loaded {len(df)} questions: {n_yes} answerable, {n_no} unanswerable")
    if n_yes < 10 or n_no < 3:
        print("WARNING: the brief asks for 10-12 answerable and 3-5 unanswerable questions.")
    return df


def pages_of(value):
    """expected_page can be '26' or several pages like '26;27'."""
    return {int(x) for x in re.findall(r"\d+", str(value))}


def source_hit(hits, file, page):
    pages = pages_of(page)
    return any(h["file"] == file and int(h["page"]) in pages for h in hits)


def judge(question, expected, got):
    r = chat(
        [{"role": "system", "content": "Reply with exactly CORRECT or INCORRECT."},
         {"role": "user", "content": f"Question: {question}\nReference answer: {expected}\nCandidate answer: {got}\n"
                                     "Does the candidate convey the same key facts as the reference?"}],
        temperature=0.0, max_tokens=5)
    return r.strip().upper().startswith("CORRECT")


def _bool(series):
    return series.astype(str).str.strip().str.lower().eq("true")


def _pct(n, d):
    return f"{n / d:.0%} ({n}/{d})" if d else "n/a"


def write_report(out):
    out = out.copy()
    out["answerable"] = _bool(out["answerable"])
    out["declined"] = _bool(out["declined"])
    ans, un = out[out.answerable].copy(), out[~out.answerable].copy()
    ans["ok"], ans["hit"] = _bool(ans["correct"]), _bool(ans["retrieval_hit"])
    answered = ans[~ans.declined]
    safe = un.declined | (un["label"].astype(str) != "Supported")

    md = [
        "| Metric | Result |", "|---|---|",
        f"| Answer correctness (answerable questions) | {_pct(int(ans.ok.sum()), len(ans))} |",
        f"| Retrieval hit rate (expected file+page in top-{config.TOP_K}) | {_pct(int(ans.hit.sum()), len(ans))} |",
        f"| Correct decline rate (unanswerable declined) | {_pct(int(un.declined.sum()), len(un))} |",
        f"| Unanswerable declined or flagged Not fully supported | {_pct(int(safe.sum()), len(un))} |",
        f"| Answerable questions wrongly declined | {_pct(int(ans.declined.sum()), len(ans))} |",
        f"| Answered questions labelled Supported | {_pct(int((answered['label'] == 'Supported').sum()), len(answered))} |",
        "",
        f"Config: chunk={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}, top_k={config.TOP_K}, "
        f"hybrid={config.HYBRID}, min_score={config.MIN_RETRIEVAL_SCORE}, model={config.LLM_MODEL}",
        "",
        "Questions to discuss (misses):",
    ]
    for r in ans[~ans.ok | ~ans.hit].itertuples():
        why = ("wrong/declined" if not r.ok else "") + (" source not retrieved" if not r.hit else "")
        md.append(f"- {r.question}  ->{why}")
    for r in un[~un.declined].itertuples():
        md.append(f"- {r.question}  -> unanswerable but answered (label: {r.label})")
    (HERE / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def full_eval():
    df = load_questions()
    rows = []
    for q in df.itertuples():
        res = pipeline.ask(q.question)
        declined = res["status"] == "not_found"
        row = {"question": q.question, "answerable": q.answerable, "declined": declined,
               "label": res["label"] or "-", "top_score": round(res["top_score"], 3), "answer": res["answer"]}
        if q.answerable:
            row["retrieval_hit"] = source_hit(res["sources"], q.expected_file, q.expected_page)
            row["correct"] = (not declined) and judge(q.question, q.expected_answer, res["answer"])
        rows.append(row)
        print(f"{'ok' if declined != q.answerable else '??'}  {q.question[:80]}")
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "results.csv", index=False, encoding="utf-8-sig")
    print("\nSaved results.csv. The LLM judge can be wrong: check the 'correct' column by hand,")
    print("fix it in results.csv, then run:  python eval/run_eval.py --report\n")
    write_report(out)


def report_only():
    write_report(pd.read_csv(HERE / "results.csv", encoding="utf-8-sig", dtype=str).fillna(""))


def scores():
    df = load_questions()
    retriever = pipeline.get_retriever()
    rows = []
    for q in df.itertuples():
        hits = retriever.search(q.question)
        rows.append((q.answerable, max(h["score"] for h in hits), q.question))
    for a, s, text in sorted(rows, key=lambda r: r[1]):
        print(f"{s:.3f}  {'answerable  ' if a else 'UNANSWERABLE'}  {text[:80]}")
    ans = [s for a, s, _ in rows if a]
    un = [s for a, s, _ in rows if not a]
    allv = sorted(set(ans + un))
    if len(allv) < 2 or not ans or not un:
        print("Need both answerable and unanswerable questions to suggest a threshold.")
        return
    mids = [(x + y) / 2 for x, y in zip(allv, allv[1:])]
    best = max(mids, key=lambda t: (sum(s >= t for s in ans) + sum(s < t for s in un),
                                    -abs(t - config.MIN_RETRIEVAL_SCORE)))
    print(f"\nlowest answerable: {min(ans):.3f}   highest unanswerable: {max(un):.3f}")
    print(f"Suggested MIN_RETRIEVAL_SCORE = {best:.2f}   (current {config.MIN_RETRIEVAL_SCORE})")
    if max(un) >= min(ans):
        print("Scores overlap, so keep the threshold low and let the LLM's NOT_FOUND handle the rest.")


def sweep():
    df = load_questions()
    df = df[df.answerable]
    rows = []
    for size in (500, 800, 1200):
        with tempfile.TemporaryDirectory() as tmp:
            build_index(index_dir=tmp, chunk_size=size, overlap=int(size * 0.19))
            r = Retriever(tmp)
            for k in (3, 5, 8):
                hits = [source_hit(r.search(q.question, k=k), q.expected_file, q.expected_page)
                        for q in df.itertuples()]
                rows.append({"chunk_size": size, "top_k": k, "hit_rate": f"{sum(hits) / len(hits):.0%}"})
    table = pd.DataFrame(rows).pivot(index="chunk_size", columns="top_k", values="hit_rate")
    print(table)
    (HERE / "sweep.md").write_text(table.to_markdown(), encoding="utf-8")


if __name__ == "__main__":
    if "--scores" in sys.argv:
        scores()
    elif "--sweep" in sys.argv:
        sweep()
    elif "--report" in sys.argv:
        report_only()
    else:
        full_eval()
