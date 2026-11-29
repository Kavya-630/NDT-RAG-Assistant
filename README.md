---
title: NDT Document QA
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
---

# NDT Document Q&A Assistant (RAG with Source Citations)

A question-answering app over a small set of Non-Destructive Testing (NDT) documents. You ask a question, the system retrieves the most relevant passages, and an LLM answers **using only those passages**. Every answer shows the source file and page it came from. If the documents do not cover the question, the app says so. After answering, a verification step labels the answer **Supported** or **Not fully supported**.

## Features

- **Chat interface** (Gradio) showing the answer, a verification badge, a confidence indicator, and source excerpts with file names and page numbers. Sources actually cited in the answer are highlighted.
- **Grounded answers**: the LLM may only use the numbered context passages and must cite them like `[1]` or `[2][3]`.
- **Declines when the answer is not in the documents**, through two layers: a retrieval-score gate (no LLM call) and an LLM `NOT_FOUND` reply.
- **Verification step**: an LLM claim-by-claim check combined with a sentence-to-chunk similarity check.
- **Hybrid retrieval**: semantic search (FAISS) plus keyword search (BM25), combined with Reciprocal Rank Fusion. Can be toggled in the UI.
- **Upload your own PDFs** from the interface; the index is rebuilt automatically.
- **Evaluation scripts** for answer correctness, retrieval hit rate, correct-decline rate, and a chunk-size x top-k sweep.

## Pipeline

```
PDF -> page text -> clean -> page-bounded chunks -> bge-small embeddings -> FAISS (+ BM25)

Question -> top-k retrieval -> decline gate -> LLM (cite or NOT_FOUND) -> verifier -> UI
```

1. **Ingest** (`rag/ingest.py`): PyMuPDF extracts text per page. Repeated headers and footers are removed, hyphenated line breaks are joined, bare page numbers are dropped, and the text is split into overlapping chunks that never cross a page boundary, so every chunk has an exact page number.
2. **Index**: each chunk is embedded with `BAAI/bge-small-en-v1.5` (normalized vectors, so inner product equals cosine similarity) and stored in a FAISS `IndexFlatIP`. Chunk metadata (file, page, text) is stored in `chunks.json`.
3. **Retrieve** (`rag/retriever.py`): the query is embedded (with the BGE query prefix) and the top 20 semantic candidates are fetched. In hybrid mode, the top 20 BM25 keyword candidates are fused with them using Reciprocal Rank Fusion. At most 2 chunks per page are kept, and the final top-k (default 5) is returned.
4. **Decline gate** (`rag/pipeline.py`): if the best cosine score is below `MIN_RETRIEVAL_SCORE`, the app declines without calling the LLM.
5. **Generate** (`rag/generator.py`): the LLM receives the numbered passages, with file and page, and a system prompt that requires citations and allows the exact reply `NOT_FOUND`.
6. **Verify** (`rag/verifier.py`): see below.
7. **Display** (`app.py`): answer, badge, confidence, and grouped source excerpts.

## Project structure

```
ndt-rag/
├── app.py                  # Gradio UI
├── requirements.txt
├── README.md
├── rag/
│   ├── config.py           # all tunable settings
│   ├── embedder.py         # sentence-embedding model wrapper
│   ├── ingest.py           # PDF -> chunks -> FAISS index
│   ├── retriever.py        # semantic + BM25 hybrid retrieval
│   ├── generator.py        # prompt and answer generation
│   ├── verifier.py         # Supported / Not fully supported check
│   ├── llm.py              # OpenAI-compatible chat client
│   └── pipeline.py         # ask(), PDF upload, confidence score
├── scripts/
│   └── build_index.py      # build the index from data/pdfs
├── eval/
│   ├── questions.csv       # test questions and expected answers
│   └── run_eval.py         # metrics and chunk-size/top-k sweep
└── data/
    ├── pdfs/               # source documents
    └── index/              # faiss.index and chunks.json (generated)
```

## Documents

The index is built from four public NDT documents in `data/pdfs/`:

| Document | Type |
|---|---|
| AA050 New NDT Apprenticeship Guidance Doc | Introduction to common NDT methods |
| EC-SRC-0003 NDT and NDE Requirements rev 2.0 | Supplier quality requirements |
| NondestructiveTestingNDT | Handbook-style overview |
| TCS-13 (IAEA) | Technical guidance on NDT |

Together they produce about 695 chunks. You can add or replace PDFs; scanned PDFs without a text layer need OCR first, since the pipeline reads embedded text only.

## Setup

**Requirements:** Python 3.10+ (developed on 3.12) and an API key for any OpenAI-compatible LLM endpoint.

```bash
git clone <your-repo-url>
cd ndt-rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install openai                 # used by rag/llm.py (add it to requirements.txt)
```

### Configure the LLM

The app talks to any OpenAI-compatible chat endpoint. Defaults point to Groq with Llama 3.3 70B.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | none (required) | API key for the endpoint |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Endpoint base URL |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Model name |
| `MAX_NEW_TOKENS` | `500` | Maximum answer length |
| `TEMPERATURE` | `0.1` | Sampling temperature |

```bash
export LLM_API_KEY=your_key_here           # Windows PowerShell: $env:LLM_API_KEY="your_key_here"
```

Never commit your key. Keep it in environment variables or in your hosting platform's secrets.

### Build the index and run

```bash
# put 3-5 PDFs in data/pdfs/
python scripts/build_index.py
python app.py
```

Open the local URL that Gradio prints (usually http://127.0.0.1:7860). If `data/index/` is missing, the app builds it on first use.

## Usage

1. Type a question, for example: *What are the main steps of liquid penetrant testing?*
2. Read the answer. Citations like `[1]` refer to the numbered sources on the right.
3. Check the badge (**Supported** or **Not fully supported**), the confidence label, and any notes about weak claims.
4. Expand the Sources panel to see the file, page, similarity score, and excerpt. Cited sources are highlighted.
5. Toggle **Hybrid search** to compare semantic-only and semantic + keyword retrieval.
6. Optionally upload your own PDFs under **Upload your own PDFs**. The whole index is rebuilt, so large uploads take a moment.

Questions the documents cannot answer return **Not found in the documents.**

## Design choices

| Setting | Value | Reason |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` | Small, fast, strong retrieval quality for its size; runs on CPU |
| Chunk size | 800 characters | Large enough to hold a full idea or procedure step, small enough to keep embeddings focused |
| Overlap | 150 characters | Avoids losing sentences that fall on a chunk boundary |
| Top-k | 5 | Enough context for multi-part answers without flooding the prompt |
| Candidates per retriever | 20 | A wider pool for fusion to rerank |
| RRF constant | 60 | Standard value; balances semantic and keyword ranks |
| Chunks per page cap | 2 | Keeps sources varied across pages |
| Retrieval decline threshold | 0.40 cosine | Skips the LLM when nothing relevant is retrieved |
| Sentence similarity threshold | 0.55 | Minimum match between an answer sentence and the retrieved text |

All values live in `rag/config.py`. Chunk size and top-k should be validated with the sweep (see Evaluation). The two thresholds are starting points and should be tuned on your test set.

### How embeddings and similarity search work

Each chunk is turned into a vector by the embedding model, so passages with similar meaning end up close together. Vectors are normalized to length 1, which makes the inner product equal to cosine similarity. FAISS `IndexFlatIP` compares the query vector against every chunk vector and returns the highest scores. BM25 adds exact keyword matching, which helps with standards numbers, acronyms, and technical terms that embeddings can blur.

## Verification: Supported vs Not fully supported

The label comes from two independent checks, and **both must pass** for **Supported**:

1. **LLM claim check**: a second LLM call splits the answer into factual claims and judges each against the retrieved context. The check passes only if every claim is supported. If the verifier's output cannot be parsed, the answer is treated as not supported.
2. **Similarity check**: each answer sentence (citations removed) is embedded and compared with the retrieved chunks. The check passes only if every sentence has a best-chunk cosine similarity of at least `SENT_SIM_THRESHOLD`.

### Confidence indicator

```
confidence = 0.4 * normalized top retrieval score
           + 0.3 * share of claims supported by the LLM check
           + 0.3 * share of sentences passing the similarity check
```

The top retrieval score is normalized as `(score - 0.3) / 0.5`, clipped to 0-1. The result is shown as **High** (0.75 or more), **Medium** (0.50 or more), or **Low**.

## Evaluation

Test questions are stored in `eval/questions.csv`:

| Column | Meaning |
|---|---|
| `question` | The test question |
| `expected_answer` | Short reference answer (empty for unanswerable questions) |
| `expected_file` | PDF file name where the answer is found |
| `expected_page` | Page number of the answer |
| `answerable` | `yes` or `no` |

Write 15 to 20 questions, including 3 to 5 the documents cannot answer. For the unanswerable set, include a few that are about NDT but not covered by your PDFs, because off-topic questions are declined trivially and do not test the verifier.

```bash
python eval/run_eval.py            # full metrics -> eval/results.csv and eval/results.md
python eval/run_eval.py --sweep    # chunk size x top-k retrieval hit rate (no LLM calls) -> eval/sweep.md
```

### Metrics reported

- **Answer correctness**: share of answerable questions answered correctly (judged by an LLM against the reference answer).
- **Retrieval hit rate**: share of answerable questions where the expected file and page appear in the top-k sources.
- **Correct decline rate**: share of unanswerable questions the system declined.
- **Supported rate**: share of answered questions labelled Supported.

## Results

> Fill this section after running the evaluation. Do not report numbers you have not measured.

| Metric | Value |
|---|---|
| Answer correctness | _TBD_ |
| Retrieval hit rate (file + page in top-5) | _TBD_ |
| Correct decline rate (unanswerable) | _TBD_ |
| Answered questions labelled Supported | _TBD_ |

Chunk size x top-k sweep (retrieval hit rate):

| chunk_size \ top_k | 3 | 5 | 8 |
|---|---|---|---|
| 500 | _TBD_ | _TBD_ | _TBD_ |
| 800 | _TBD_ | _TBD_ | _TBD_ |
| 1200 | _TBD_ | _TBD_ | _TBD_ |

## Deploy on Hugging Face Spaces

1. Create a new **Gradio** Space and push this repository, including the prebuilt `data/index/` folder.
2. Under **Settings -> Secrets**, add `LLM_API_KEY` (and optionally `LLM_BASE_URL` and `LLM_MODEL`).
3. The Space starts with `app.py`, as set in the front matter at the top of this file.

## Limitations

- Only embedded PDF text is read; scanned documents need OCR first.
- Tables and figures are extracted as plain text, so table-heavy answers may be incomplete.
- Chunks do not cross page boundaries, so an answer that spans two pages is retrieved as separate chunks.
- The verifier is strict: every claim must pass, so long answers may be labelled **Not fully supported** even when mostly correct.
- Uploading PDFs rebuilds the whole index, which is slow for large collections.
- Answer quality depends on the chosen LLM and on thresholds tuned for your documents.

## Possible improvements

- Reranking retrieved chunks with a cross-encoder.
- OCR support for scanned PDFs.
- Cross-page chunking or neighboring-chunk expansion.
- Incremental indexing for uploaded files.
- Streaming answers in the UI.

## Tech stack

Python, Gradio, PyMuPDF, sentence-transformers (`BAAI/bge-small-en-v1.5`), FAISS, rank-bm25, and an OpenAI-compatible LLM API (Groq with Llama 3.3 70B by default).