"""
qdrant_db.py

Minimal Qdrant client wrapper.

Requirements:
- qdrant-client (pip install qdrant-client)

This module provides a thin, production-ready wrapper around the Qdrant client
to replace simple Faiss workflows.

Faiss -> Qdrant quick migration examples:

Faiss (add vectors)
    xb = np.random.random((100, 128)).astype('float32')
    index.add(xb)

Qdrant equivalent
    db = QdrantDB("my_collection", dim=128)
    db.upsert(vectors=xb, ids=range(100))

Faiss (search)
    D, I = index.search(xq, k)

Qdrant equivalent
    results = db.search(query_vector=xq[0], top_k=k)
    # results -> list of { "id": ..., "score": ..., "payload": ... }

Keep it small and explicit. This wrapper:
- ensures the collection exists
- upserts vectors + optional payloads
- searches for nearest neighbours
- deletes a collection

Author: minimal wrapper
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # optional convenience
except Exception:
    np = None  # type: ignore

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams


__all__ = ["QdrantDB"]


class QdrantDB:
    """
    Minimal Qdrant wrapper.

    Args:
        collection_name: name of the collection to use/create.
        dim: dimensionality of vectors stored in the collection.
        host: qdrant host or None for local/default.
        port: qdrant http port (int) or None to use default client behaviour.
        prefer_grpc: whether to prefer gRPC transport.
        distance: similarity distance metric (Distance.COSINE / Distance.EUCLID / Distance.DOT).

    Notes:
        - Ensure qdrant is running and qdrant-client is installed.
        - Vectors accepted as lists or numpy arrays. Numpy arrays are converted with .tolist().
    """

    def __init__(
        self,
        collection_name: str,
        dim: int,
        host: Optional[str] = None,
        port: Optional[int] = None,
        prefer_grpc: bool = False,
        distance: Distance = Distance.COSINE,
    ) -> None:
        self.collection_name = collection_name
        self.dim = int(dim)
        self.distance = distance

        client_args: Dict[str, Any] = {}
        if host:
            client_args["host"] = host
        if port:
            client_args["port"] = port
        if prefer_grpc:
            client_args["prefer_grpc"] = True

        self._client = QdrantClient(**client_args) if client_args else QdrantClient()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create collection if it does not exist."""
        existing = self._client.get_collections().collections
        names = {c.name for c in existing}
        if self.collection_name in names:
            return
        params = VectorParams(size=self.dim, distance=self.distance)
        self._client.create_collection(collection_name=self.collection_name, vectors_config=params)

    def upsert(
        self,
        vectors: Sequence[Sequence[float]],
        ids: Optional[Sequence[Union[int, str]]] = None,
        payloads: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        batch_size: int = 500,
    ) -> None:
        """
        Upsert vectors and optional payloads.

        Args:
            vectors: iterable of vectors (list of floats or 1D numpy arrays).
            ids: iterable of ids (int or str). If None, integer ids starting at 0 are used.
            payloads: iterable of dict payloads or None. If provided, length must match vectors.
            batch_size: upsert in batches to avoid huge requests.

        Example:
            db.upsert(vectors=xb, ids=range(len(xb)), payloads=[{"text": t} for t in texts])
        """
        vecs = self._to_2d_list(vectors)
        n = len(vecs)
        if ids is None:
            ids_list: List[Union[int, str]] = list(range(n))
        else:
            ids_list = list(ids)
            if len(ids_list) != n:
                raise ValueError("Length of ids must match number of vectors.")

        if payloads is None:
            payloads_list: List[Optional[Dict[str, Any]]] = [None] * n
        else:
            payloads_list = list(payloads)
            if len(payloads_list) != n:
                raise ValueError("Length of payloads must match number of vectors.")

        points: List[PointStruct] = []
        for idx, vec, pl in zip(ids_list, vecs, payloads_list):
            points.append(PointStruct(id=idx, vector=vec, payload=pl))

            if len(points) >= batch_size:
                self._client.upsert(collection_name=self.collection_name, points=points)
                points = []

        if points:
            self._client.upsert(collection_name=self.collection_name, points=points)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        with_payload: bool = True,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search nearest neighbors.

        Args:
            query_vector: single query vector (1D list or numpy array).
            top_k: number of neighbors to return.
            with_payload: include payloads in the result.
            score_threshold: optional minimal score to keep a result.

        Returns:
            List of dicts with keys: "id", "score", "payload" (if requested).

        Example:
            r = db.search(query_vector=xq[0], top_k=5)
            for hit in r:
                print(hit["id"], hit["score"], hit.get("payload"))
        """
        q = self._to_1d_list(query_vector)
        raw = self._client.search(
            collection_name=self.collection_name,
            query_vector=q,
            limit=top_k,
            with_payload=with_payload,
        )
        results: List[Dict[str, Any]] = []
        for p in raw:
            # p.id may be int or uuid; p.score is distance-based
            entry = {"id": p.id, "score": p.score}
            if with_payload:
                entry["payload"] = p.payload
            # apply optional threshold
            if score_threshold is not None and (p.score is None or p.score < score_threshold):
                continue
            results.append(entry)
        return results

    def delete_collection(self) -> None:
        """Delete the collection from Qdrant (irreversible)."""
        self._client.delete_collection(collection_name=self.collection_name)

    # Helper utilities
    def _to_1d_list(self, v: Sequence[float]) -> List[float]:
        if np is not None and isinstance(v, np.ndarray):
            return v.astype(float).tolist()
        return list(float(x) for x in v)

    def _to_2d_list(self, vectors: Sequence[Sequence[float]]) -> List[List[float]]:
        # Accept list of lists or numpy 2d arrays
        if np is not None and isinstance(vectors, np.ndarray):
            if vectors.ndim != 2:
                raise ValueError("Numpy array must be 2-dimensional.")
            return vectors.astype(float).tolist()
        out: List[List[float]] = []
        for row in vectors:
            out.append(self._to_1d_list(row))
        return out

    @property
    def client(self) -> QdrantClient:
        """Expose the underlying QdrantClient for advanced usage."""
        return self._client

    def info(self) -> Dict[str, Any]:
        """Return basic collection info."""
        cols = self._client.get_collections()
        for c in cols.collections:
            if c.name == self.collection_name:
                return {"name": c.name, "vectors_count": c.vectors_count if hasattr(c, "vectors_count") else None}
        return {"name": self.collection_name, "exists": False}