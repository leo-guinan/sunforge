from __future__ import annotations

import math
import multiprocessing as mp
import os
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .models import Document


STOPWORDS = {
    "about", "after", "again", "against", "also", "because", "being", "between",
    "could", "every", "first", "from", "have", "into", "just", "like", "more", "only",
    "over", "should", "some", "than", "that", "their", "there", "these", "thing", "this",
    "through", "when", "where", "which", "with", "would", "your", "http", "https",
}


@dataclass(frozen=True)
class ClusteredTerrain:
    vectors: np.ndarray
    coordinates: np.ndarray
    labels: np.ndarray
    feature_names: list[str]
    reducer: str


def _umap_worker(queue, vectors: np.ndarray, n_neighbors: int, min_dist: float, random_state: int) -> None:
    try:
        from umap import UMAP  # type: ignore

        reducer = UMAP(
            n_components=2,
            n_neighbors=max(2, min(n_neighbors, len(vectors) - 1)),
            min_dist=min_dist,
            metric="cosine",
            random_state=random_state,
        )
        queue.put({"ok": True, "coords": reducer.fit_transform(vectors)})
    except Exception as e:  # pragma: no cover - depends on local umap/numba state
        queue.put({"ok": False, "error": f"{type(e).__name__}: {e}"})


def _umap_coordinates(vectors: np.ndarray, n_neighbors: int, min_dist: float, random_state: int, timeout_s: int = 25) -> np.ndarray:
    """Run UMAP in a child process so a numba/umap import hang cannot freeze the build."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_umap_worker, args=(queue, vectors, n_neighbors, min_dist, random_state))
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(3)
        raise RuntimeError("UMAP timed out")
    if queue.empty():
        raise RuntimeError(f"UMAP process exited without result: {proc.exitcode}")
    result = queue.get()
    if not result.get("ok"):
        raise RuntimeError(result.get("error", "UMAP failed"))
    return np.asarray(result["coords"], dtype=float)


def _svd_coordinates(vectors: np.ndarray, random_state: int) -> np.ndarray:
    if len(vectors) == 1:
        return np.array([[0.0, 0.0]])
    n_components = 2 if vectors.shape[1] >= 2 else 1
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    coords = svd.fit_transform(vectors)
    if coords.shape[1] == 1:
        coords = np.column_stack([coords[:, 0], np.zeros(len(coords))])
    return coords


def cluster_documents(
    documents: list[Document],
    max_clusters: int = 7,
    random_state: int = 42,
    reducer_factory: Callable[[np.ndarray], np.ndarray] | None = None,
    require_umap: bool = False,
) -> ClusteredTerrain:
    if not documents:
        raise ValueError("Cannot cluster zero documents")

    texts = [d.text for d in documents]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        min_df=1,
        max_features=1200,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b",
    )
    matrix = vectorizer.fit_transform(texts)
    vectors = matrix.toarray()
    feature_names = list(vectorizer.get_feature_names_out())

    reducer_name = "umap"
    if reducer_factory is not None:
        coords = reducer_factory(vectors)
    else:
        try:
            if os.environ.get("SUNFORGE_DISABLE_UMAP"):
                raise RuntimeError("UMAP disabled by SUNFORGE_DISABLE_UMAP")
            coords = _umap_coordinates(vectors, n_neighbors=10, min_dist=0.05, random_state=random_state)
        except Exception as e:
            if require_umap:
                raise
            reducer_name = f"fallback_svd_after_umap_failure:{type(e).__name__}"
            coords = _svd_coordinates(vectors, random_state=random_state)

    k = max(1, min(max_clusters, len(documents), int(math.sqrt(len(documents))) or 1))
    if k == 1:
        labels = np.zeros(len(documents), dtype=int)
    else:
        labels = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(coords)

    return ClusteredTerrain(
        vectors=vectors,
        coordinates=np.asarray(coords, dtype=float),
        labels=np.asarray(labels, dtype=int),
        feature_names=feature_names,
        reducer=reducer_name,
    )


def top_terms_for_indices(vectors: np.ndarray, feature_names: list[str], indices: list[int], limit: int = 5) -> list[str]:
    if not indices:
        return []
    mean = vectors[indices].mean(axis=0)
    order = np.argsort(mean)[::-1]
    terms: list[str] = []
    for idx in order:
        term = feature_names[int(idx)]
        if not term or term.lower() in STOPWORDS:
            continue
        terms.append(term)
        if len(terms) >= limit:
            break
    return terms


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))
