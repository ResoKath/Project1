"""
Vector Retrieval Indexer Module.

Wraps FAISS / NumPy Cosine Search:
  - Stores reference fingerprint embeddings in index.
  - Queries distorted probe snippets against the database.
  - Returns Top-K nearest neighbors and similarity scores.
"""

from typing import Tuple, List, Optional
import numpy as np

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


class VectorRetrievalIndex:
    """
    High-efficiency Vector Database for Audio Fingerprint Retrieval.
    Since embeddings are L2-normalized, Inner Product equals Cosine Similarity.
    """
    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.reference_ids: List[int] = []
        self.reference_embeddings: Optional[np.ndarray] = None
        
        if HAS_FAISS:
            # IndexFlatIP computes exact inner product (Cosine Similarity for unit vectors)
            self.index = faiss.IndexFlatIP(embedding_dim)
        else:
            self.index = None

    def add(self, embeddings: np.ndarray, track_ids: List[int]):
        """
        Add reference embeddings to index.
        Args:
            embeddings: (N, embedding_dim) float32 array
            track_ids: List of integer track IDs corresponding to rows
        """
        assert embeddings.shape[1] == self.embedding_dim
        embeddings = embeddings.astype(np.float32)
        
        # Ensure L2 normalized
        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True) + 1e-8
        embeddings = embeddings / norms

        self.reference_ids.extend(track_ids)
        
        if HAS_FAISS:
            self.index.add(embeddings)
        else:
            if self.reference_embeddings is None:
                self.reference_embeddings = embeddings
            else:
                self.reference_embeddings = np.vstack([self.reference_embeddings, embeddings])

    def search(self, query_embeddings: np.ndarray, top_k: int = 1) -> Tuple[np.ndarray, List[List[int]]]:
        """
        Search for nearest fingerprints.
        
        Returns:
            distances: (Q, top_k) Cosine similarities (higher is closer)
            retrieved_ids: (Q, top_k) Track IDs
        """
        query_embeddings = query_embeddings.astype(np.float32)
        norms = np.linalg.norm(query_embeddings, axis=-1, keepdims=True) + 1e-8
        query_embeddings = query_embeddings / norms

        if HAS_FAISS:
            sims, indices = self.index.search(query_embeddings, top_k)
            retrieved_ids = [[self.reference_ids[idx] for idx in row] for row in indices]
            return sims, retrieved_ids
        else:
            # NumPy matrix dot product fallback
            sim_matrix = np.dot(query_embeddings, self.reference_embeddings.T) # (Q, N)
            top_k_indices = np.argsort(-sim_matrix, axis=-1)[:, :top_k]
            top_k_sims = np.take_along_axis(sim_matrix, top_k_indices, axis=-1)
            retrieved_ids = [[self.reference_ids[idx] for idx in row] for row in top_k_indices]
            return top_k_sims, retrieved_ids

