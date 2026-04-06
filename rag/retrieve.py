import numpy as np
import faiss


def build_faiss_index(embeddings: np.ndarray):
    vector_dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(vector_dim)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def filter_documents_by_asset_id(
    chunks: list,
    embeddings: np.ndarray,
    asset_id: str,
):
    """Return only the chunks and embeddings that match a canonical asset_id."""
    if not asset_id:
        return embeddings, chunks

    matching_indices = [
        idx for idx, chunk in enumerate(chunks) if chunk.get("asset_id") == asset_id
    ]
    if not matching_indices:
        return np.empty((0, embeddings.shape[1]), dtype="float32"), []

    return embeddings[matching_indices], [chunks[idx] for idx in matching_indices]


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


