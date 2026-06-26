from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone

import numpy as np

from .clustering import cluster_documents, top_terms_for_indices, word_count
from .models import Artifact, Document, Planet, SolarSystem, Sun


PALETTE = ["#14b8a6", "#8b5cf6", "#f97316", "#38bdf8", "#f43f5e", "#a3e635", "#eab308", "#ec4899"]


def build_solar_system(
    documents: list[Document],
    user_id: str,
    max_planets: int = 7,
    reducer_factory=None,
    require_umap: bool = False,
) -> SolarSystem:
    if not documents:
        raise ValueError("Cannot build a sun from zero documents")

    terrain = cluster_documents(
        documents,
        max_clusters=max_planets,
        reducer_factory=reducer_factory,
        require_umap=require_umap,
    )
    total_words = sum(word_count(d.text) for d in documents)
    active_days = len({d.timestamp.date().isoformat() for d in documents})
    display = _display_name(user_id)

    sun = Sun(
        id=_stable_id("sun", user_id),
        user_id=user_id,
        display_name=display,
        description=f"{display}'s proof-of-search sun: {len(documents)} dated artifacts across {active_days} active days.",
        mass=round(min(80.0, 10 + math.log1p(total_words) * 2.5 + len(documents) / 20 + active_days / 15), 3),
        color="#f59e0b",
        emissions=_global_terms(terrain.vectors, terrain.feature_names, 6),
        document_count=len(documents),
        word_count=total_words,
        active_days=active_days,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )

    planets: list[Planet] = []
    cluster_ids = sorted(set(int(x) for x in terrain.labels))
    max_cluster_docs = max(sum(terrain.labels == cid) for cid in cluster_ids)
    for order, cid in enumerate(cluster_ids):
        indices = [i for i, label in enumerate(terrain.labels) if int(label) == cid]
        terms = top_terms_for_indices(terrain.vectors, terrain.feature_names, indices, 5)
        if not terms:
            terms = [f"cluster {cid}"]
        coords = terrain.coordinates[indices]
        centroid = coords.mean(axis=0)
        artifacts = _artifacts_for_cluster(documents, terrain.coordinates, indices, terms, limit=4)
        cluster_weight = len(indices) / max_cluster_docs if max_cluster_docs else 0.0
        proof_score = round(min(1.0, 0.35 + (len(artifacts) / 4) * 0.35 + cluster_weight * 0.30), 3)
        name = _planet_name(terms)
        planets.append(
            Planet(
                id=_stable_id("planet", user_id, str(cid), name),
                name=name,
                summary=f"UMAP cluster {cid}: {len(indices)} documents orbiting {', '.join(terms[:3])}; {len(artifacts)} quote-backed artifacts pinned.",
                cluster_id=cid,
                orbit=round(0.22 + (1 - cluster_weight) * 0.64, 3),
                mass=round(6 + math.log1p(len(indices)) * 4 + len(artifacts), 3),
                color=PALETTE[order % len(PALETTE)],
                proof_score=proof_score,
                attestation_status=_status(len(artifacts), proof_score),
                receipt_id=_stable_id("rcpt", user_id, str(cid), str(len(artifacts))),
                centroid=[round(float(centroid[0]), 5), round(float(centroid[1]), 5)],
                top_terms=terms,
                artifacts=artifacts,
            )
        )

    planets.sort(key=lambda p: (-p.mass, p.name))
    visible_spectrum = _visible_spectrum(sun, planets)
    return SolarSystem(
        sun=sun,
        planets=planets,
        provenance={
            "builder": "sunforge",
            "version": "0.1.0",
            "embedding": "tf-idf",
            "reducer": terrain.reducer,
            "clusterer": "kmeans-on-umap-coordinates",
            "trust_os_mapping": {
                "sun": "corpus gravity center",
                "planet": "visitable UMAP topic cluster",
                "artifact": "dated quote-backed proof-of-search receipt",
                "issue_registration": "broadcast of existence into the galaxy root repo",
            },
        },
        museum_copy={
            "title": f"{display}'s Solar Museum",
            "subtitle": "A visitable proof-of-search map: UMAP planets, quote receipts, and public registration.",
            "warning": "Not reputation. Evidence terrain. Reputation can rot quietly; terrain at least leaves footprints.",
        },
        visible_spectrum=visible_spectrum,
    )


def _visible_spectrum(sun: Sun, planets: list[Planet]) -> dict:
    """Compress a sun into a configurable human-visible instrument band.

    This is intentionally an observation budget, not a claim that the full sun fits in the eye.
    """
    wavelengths = [380, 445, 495, 570, 590, 620, 700, 740]
    max_mass = max((p.mass for p in planets), default=1.0)
    max_artifacts = max((len(p.artifacts) for p in planets), default=1)
    bands = []
    for idx, planet in enumerate(planets):
        wavelength = wavelengths[idx % len(wavelengths)]
        intensity = round(min(1.0, planet.mass / max_mass), 3)
        artifact_density = round(len(planet.artifacts) / max_artifacts, 3) if max_artifacts else 0
        bands.append(
            {
                "planet_id": planet.id,
                "label": planet.name,
                "wavelength_nm": wavelength,
                "color": _wavelength_to_hex(wavelength),
                "intensity": intensity,
                "artifact_density": artifact_density,
                "compression_reason": "mass→intensity, cluster-rank→wavelength, artifacts→band thickness",
                "human_handle": f"{planet.name}: {len(planet.artifacts)} receipts, proof {planet.proof_score}",
            }
        )
    return {
        "instrument": "visible-spectrum-safe-sun-viewer",
        "premise": "The sun is too information-dense to stare at directly; the viewer exposes a configurable visible band.",
        "default_profile": "human_visible_safe",
        "constraints": {
            "wavelength_min_nm": 380,
            "wavelength_max_nm": 740,
            "default_detail_budget": 3,
            "default_excerpt_chars": 280,
            "warning": "Changing the band changes what you can see. It does not change what the sun contains.",
        },
        "controls": {
            "band_min_nm": 380,
            "band_max_nm": 740,
            "detail_budget": 3,
            "render_mode": "photosphere",
            "artifact_policy": "centroid-nearest-first",
            "color_policy": "wavelength_nm_to_rgb",
        },
        "sun_observation": {
            "luminosity": round(min(1.0, sun.mass / 80.0), 3),
            "visible_terms": sun.emissions[:6],
            "hidden_mass_note": "Unselected topics remain outside the current band; use the controls to move the instrument, not to pretend the rest is gone.",
        },
        "bands": bands,
    }


def _wavelength_to_hex(wavelength: int) -> str:
    """Approximate visible wavelength to sRGB hex."""
    gamma = 0.8
    wl = float(wavelength)
    if 380 <= wl < 440:
        r, g, b = -(wl - 440) / (440 - 380), 0.0, 1.0
    elif 440 <= wl < 490:
        r, g, b = 0.0, (wl - 440) / (490 - 440), 1.0
    elif 490 <= wl < 510:
        r, g, b = 0.0, 1.0, -(wl - 510) / (510 - 490)
    elif 510 <= wl < 580:
        r, g, b = (wl - 510) / (580 - 510), 1.0, 0.0
    elif 580 <= wl < 645:
        r, g, b = 1.0, -(wl - 645) / (645 - 580), 0.0
    elif 645 <= wl <= 740:
        r, g, b = 1.0, 0.0, 0.0
    else:
        r, g, b = 1.0, 1.0, 1.0
    if 380 <= wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / (420 - 380)
    elif 420 <= wl < 701:
        factor = 1.0
    elif 701 <= wl <= 740:
        factor = 0.3 + 0.7 * (740 - wl) / (740 - 700)
    else:
        factor = 1.0
    def channel(c: float) -> int:
        return int(round(255 * ((c * factor) ** gamma))) if c > 0 else 0
    return f"#{channel(r):02x}{channel(g):02x}{channel(b):02x}"


def _artifacts_for_cluster(documents: list[Document], coords: np.ndarray, indices: list[int], terms: list[str], limit: int) -> list[Artifact]:
    center = coords[indices].mean(axis=0)
    ordered = sorted(indices, key=lambda i: float(np.linalg.norm(coords[i] - center)))
    out: list[Artifact] = []
    for i in ordered[:limit]:
        doc = documents[i]
        excerpt = _excerpt(doc.text, terms)
        out.append(
            Artifact(
                id=_stable_id("art", doc.id, ":".join(terms[:3])),
                title=f"{_planet_name(terms)} artifact from {doc.timestamp.date().isoformat()}",
                source_document_id=doc.id,
                timestamp=doc.timestamp.isoformat(),
                url=doc.url,
                excerpt=excerpt,
                proof_of_search=f"UMAP cluster → centroid-near source → quote. Terms: {', '.join(terms[:4])}.",
                umap_x=round(float(coords[i][0]), 5),
                umap_y=round(float(coords[i][1]), 5),
            )
        )
    return out


def _excerpt(text: str, terms: list[str], radius: int = 220) -> str:
    clean = " ".join(text.split())
    lower = clean.lower()
    positions = []
    for term in terms:
        m = re.search(rf"\b{re.escape(term.lower())}\b", lower)
        if m:
            positions.append(m.start())
    center = min(positions) if positions else 0
    start = max(0, center - radius // 2)
    end = min(len(clean), center + radius)
    val = clean[start:end]
    if start:
        val = "…" + val
    if end < len(clean):
        val += "…"
    return val


def _global_terms(vectors: np.ndarray, feature_names: list[str], limit: int) -> list[str]:
    if len(vectors) == 0:
        return []
    mean = vectors.mean(axis=0)
    order = np.argsort(mean)[::-1]
    return [feature_names[int(i)].title() for i in order[:limit]]


def _planet_name(terms: list[str]) -> str:
    return " / ".join(t.title() for t in terms[:2])


def _display_name(user_id: str) -> str:
    return user_id.strip().lstrip("@").replace("_", " ").replace("-", " ").title() or "User"


def _status(artifact_count: int, proof_score: float) -> str:
    if artifact_count >= 4 and proof_score >= 0.75:
        return "lineage-verified"
    if artifact_count >= 2 and proof_score >= 0.55:
        return "peer-vouched"
    if artifact_count >= 1:
        return "self-claimed"
    return "unvouched"


def _stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}_" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
