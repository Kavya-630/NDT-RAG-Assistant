"""PDF -> pages -> cleaned text -> page-bounded chunks -> embeddings -> FAISS index."""
import collections
import json
import re
from pathlib import Path

import faiss
import pymupdf as fitz
from . import config
from .embedder import embed_docs


def extract_pages(pdf_path):
    doc = fitz.open(pdf_path)
    pages = [(i + 1, page.get_text("text")) for i, page in enumerate(doc)]
    doc.close()
    return pages


def strip_repeated_lines(pages):
    """Remove running headers/footers: short lines that repeat on many pages."""
    if len(pages) < 4:
        return pages
    counts = collections.Counter()
    for _, text in pages:
        for line in {l.strip() for l in text.splitlines() if l.strip()}:
            counts[line] += 1
    limit = max(3, int(0.4 * len(pages)))
    repeated = {l for l, c in counts.items() if c >= limit and len(l) < 80}
    return [
        (n, "\n".join(l for l in text.splitlines() if l.strip() not in repeated))
        for n, text in pages
    ]


def clean_text(text):
    text = text.replace("\u00ad", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)              # de-hyphenate line breaks
    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.M)    # bare page numbers
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)               # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text, size, overlap):
    """Sliding window; prefers to end on a sentence/paragraph boundary."""
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            if cut > start + size * 0.5:
                end = cut + 1
        piece = text[start:end].strip()
        if len(piece) > 40:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_index(pdf_dir=None, index_dir=None, chunk_size=None, overlap=None):
    pdf_dir = Path(pdf_dir or config.PDF_DIR)
    index_dir = Path(index_dir or config.INDEX_DIR)
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir}")

    chunks = []
    for pdf in pdfs:
        pages = strip_repeated_lines(extract_pages(pdf))
        for page_no, raw in pages:
            for piece in chunk_text(clean_text(raw), chunk_size, overlap):
                chunks.append(
                    {"chunk_id": len(chunks), "file": pdf.name, "page": page_no, "text": piece}
                )
    if not chunks:
        raise ValueError("No text extracted. Scanned PDFs need OCR.")

    vectors = embed_docs([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    (index_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")    
    print(f"Indexed {len(chunks)} chunks from {len(pdfs)} PDFs -> {index_dir}")
    return len(chunks)
