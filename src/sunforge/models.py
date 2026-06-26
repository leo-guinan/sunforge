from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    timestamp: datetime
    url: str = ""
    author: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Artifact:
    id: str
    title: str
    source_document_id: str
    timestamp: str
    url: str
    excerpt: str
    proof_of_search: str
    umap_x: float
    umap_y: float


@dataclass(frozen=True)
class Planet:
    id: str
    name: str
    summary: str
    cluster_id: int
    orbit: float
    mass: float
    color: str
    proof_score: float
    attestation_status: str
    receipt_id: str
    centroid: list[float]
    top_terms: list[str]
    artifacts: list[Artifact]


@dataclass(frozen=True)
class Sun:
    id: str
    user_id: str
    display_name: str
    description: str
    mass: float
    color: str
    emissions: list[str]
    document_count: int
    word_count: int
    active_days: int
    generated_at: str


@dataclass(frozen=True)
class SolarSystem:
    sun: Sun
    planets: list[Planet]
    provenance: dict[str, Any]
    museum_copy: dict[str, str]
    visible_spectrum: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
