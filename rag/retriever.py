import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .embedder import embed_query

_STOP = set(
    "a an the of and or to in on for with is are was were be been by as at from that this it its "
    "which what how when why who does do can should".split()
)


def _tok(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class Retriever:
    def __init__(self, index_dir=None):
        d = Path(index_dir or config.INDEX_DIR)
        self.index = faiss.read_index(str(d / "faiss.index"))
        self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        # stable PDF numbers (same PDF always gets the same number)
        self.doc_ids = {f: i for i, f in enumerate(sorted({c["file"] for c in self.chunks}), 1)}
        self.bm25 = BM25Okapi([_tok(c["text"]) for c in self.chunks])

    def _semantic(self, qvec, n):
        scores, ids = self.index.search(qvec, min(n, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def _keyword(self, query, n):
        scores = self.bm25.get_scores(_tok(query))
        order = np.argsort(scores)[::-1][:n]
        return [int(i) for i in order if scores[i] > 0]

    def _cap(self, ids, k, per_page=2):
        out, seen = [], {}
        for cid in ids:
            key = (self.chunks[cid]["file"], self.chunks[cid]["page"])
            if seen.get(key, 0) < per_page:
                out.append(cid)
                seen[key] = seen.get(key, 0) + 1
            if len(out) == k:
                break
        return out

    def search(self, query, k=None, hybrid=None):
        k = k or config.TOP_K
        hybrid = config.HYBRID if hybrid is None else hybrid
        qvec = embed_query(query)
        sem = self._semantic(qvec, config.CANDIDATES)
        cos = dict(sem)

        if hybrid:
            fused = {}
            for rank, (cid, _) in enumerate(sem):
                fused[cid] = fused.get(cid, 0) + 1 / (config.RRF_K + rank + 1)
            for rank, cid in enumerate(self._keyword(query, config.CANDIDATES)):
                fused[cid] = fused.get(cid, 0) + 1 / (config.RRF_K + rank + 1)
            ids = self._cap([cid for cid, _ in sorted(fused.items(), key=lambda x: -x[1])], k)
        else:
            ids = self._cap([cid for cid, _ in sem], k)
        hits, per_doc = [], {}
        for rank, cid in enumerate(ids, 1):
            if cid not in cos:
                cos[cid] = float(np.dot(qvec[0], self.index.reconstruct(cid)))
            c = self.chunks[cid]
            doc = self.doc_ids[c["file"]]
            per_doc[doc] = per_doc.get(doc, 0) + 1
            hits.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "file": c["file"],
                    "page": c["page"],
                    "text": c["text"],
                    "score": cos[cid],
                    "doc": doc,                         # PDF number
                    "label": f"{doc}.{per_doc[doc]}",   # e.g. "2.1", "2.2"
                }
            )
        return hits