from pathlib import Path

import numpy as np

from sunforge.io import load_jsonl
from sunforge.pipeline import build_solar_system


def fake_reducer(vectors):
    # Deterministic two-dimensional terrain without importing umap in tests.
    return np.column_stack([np.arange(len(vectors)), np.arange(len(vectors)) % 2])


def test_build_solar_system_uses_reducer_and_emits_receipt_planets():
    docs = load_jsonl(Path(__file__).parents[1] / "examples" / "plus3happiness.jsonl")
    system = build_solar_system(docs, user_id="@Plus3Happiness", reducer_factory=fake_reducer, max_planets=3)
    payload = system.to_dict()

    assert payload["sun"]["user_id"] == "@Plus3Happiness"
    assert payload["sun"]["document_count"] == 5
    assert payload["planets"]
    assert payload["provenance"]["reducer"] == "umap"
    assert payload["provenance"]["clusterer"] == "kmeans-on-umap-coordinates"
    assert payload["visible_spectrum"]["instrument"] == "visible-spectrum-safe-sun-viewer"
    assert payload["visible_spectrum"]["constraints"]["wavelength_min_nm"] == 380
    assert payload["visible_spectrum"]["bands"][0]["wavelength_nm"] >= 380
    assert payload["visible_spectrum"]["bands"][0]["human_handle"]
    assert payload["planets"][0]["receipt_id"].startswith("rcpt_")
    assert payload["planets"][0]["artifacts"][0]["proof_of_search"].startswith("UMAP cluster")
    assert len(payload["planets"][0]["centroid"]) == 2
