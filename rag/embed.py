from typing import List

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(model: SentenceTransformer, texts: List[str]) -> List[List[float]]:
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def embed_query(model: SentenceTransformer, query: str):
    return model.encode([query], convert_to_numpy=True, show_progress_bar=False)[0]
