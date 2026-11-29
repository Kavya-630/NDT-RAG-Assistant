from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = ROOT / "data" / "index"

# Embeddings. For all-MiniLM-L6-v2 set QUERY_PREFIX = "".
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chunking / retrieval
CHUNK_SIZE = 800          # characters
CHUNK_OVERLAP = 150
TOP_K = 5
HYBRID = True             # semantic + BM25 with Reciprocal Rank Fusion
RRF_K = 60
CANDIDATES = 20           # candidates pulled from each retriever before fusion

# Thresholds (tune on your eval set)
MIN_RETRIEVAL_SCORE = 0.40   # best cosine below this -> decline without calling the LLM
SENT_SIM_THRESHOLD = 0.55    # answer sentence vs. retrieved chunks

# LLM via Hugging Face Inference Providers (needs HF_TOKEN)
import os
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_NEW_TOKENS = os.environ.get("MAX_NEW_TOKENS", 500)
TEMPERATURE = os.environ.get("TEMPERATURE", 0.1)
