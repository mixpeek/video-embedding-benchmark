"""Model identity from Mixpeek's public model registry (https://mixpeek.com/models).

Every adapter names its model by registry id. The registry pins what "the model" means:
the Hugging Face repo and the commit for open weights, the API model name for hosted
ones, and the preprocessing the model expects. Results record that identity, so a row
in the table names exactly the weights that produced it.

The catalog is read through minipeek (pip install -r requirements.txt), which caches it
for a day and needs no key.
"""

from __future__ import annotations

import re

REGISTRY_URL = "https://mixpeek.com/models/{}"


def record(model_id: str) -> dict:
    from minipeek import registry

    rec = next((m for m in registry.catalog() if m.get("id") == model_id), None)
    if rec is None:
        raise KeyError(f"{model_id} is not in the model registry")
    return rec


def weights(model_id: str) -> tuple[str, str | None]:
    """(Hub repo, pinned commit) for an open-weights registry model."""
    rec = record(model_id)
    for ref in rec.get("refs") or []:
        m = re.match(r"^hf://([^@]+)(?:@(.+))?$", ref)
        if m:
            return m.group(1), m.group(2)
    raise ValueError(f"{model_id} has no Hugging Face weights in the registry")


def snapshot(model_id: str) -> str:
    """Local path of the registry-pinned Hub snapshot (downloaded on first use)."""
    from huggingface_hub import snapshot_download

    repo, rev = weights(model_id)
    return snapshot_download(repo, revision=rev)


def identity(model_id: str | None, backend: str) -> dict:
    """What results/<model>.json records about the model that produced it."""
    if model_id is None:
        return {"registry_id": None, "note": "not in the Mixpeek model registry", "backend": backend}
    rec = record(model_id)
    return {"registry_id": model_id, "registry_url": REGISTRY_URL.format(model_id),
            "weights": (rec.get("refs") or [None])[0], "backend": backend}
