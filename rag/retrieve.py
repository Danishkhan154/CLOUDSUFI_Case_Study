import numpy as np
import faiss


def build_faiss_index(embeddings: np.ndarray):
    vector_dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(vector_dim)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def retrieve_top_k(index: faiss.IndexFlatIP, query_vector: np.ndarray, metadata: list, top_k: int = 5) -> list:
    query_vector = query_vector.astype("float32").reshape(1, -1)
    faiss.normalize_L2(query_vector)
    distances, indices = index.search(query_vector, top_k)
    results = []
    for idx in indices[0]:
        if idx < 0 or idx >= len(metadata):
            continue
        results.append(metadata[idx])
    return results
