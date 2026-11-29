from functools import lru_cache

from sentence_transformers import SentenceTransformer

from . import config


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(config.EMBED_MODEL)


def embed_docs(texts, batch_size=32):
    """Normalized float32 embeddings -> inner product == cosine similarity."""
    return get_model().encode(
        list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")


def embed_query(query):
    return embed_docs([config.QUERY_PREFIX + query])
