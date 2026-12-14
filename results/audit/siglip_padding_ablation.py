"""Isolate the SigLIP change: the same pinned weights through minipeek, query text padded
the old adapter's way (padding=True, i.e. none for one query) instead of to 64 tokens.
Writes results/audit/siglip2_so400m_oldpadding.json."""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import benchmark as B  # noqa: E402
from models import siglip_embed  # noqa: E402
from models.base import EmbeddingResult  # noqa: E402

B.RESULTS_DIR = Path(__file__).resolve().parent  # results/audit


def old_padding_text(self, text):
    inner = self.model
    with torch.no_grad():
        x = inner.proc(text=[text], return_tensors="pt", padding=True)
        v = inner.model.get_text_features(**x).numpy()[0].astype(np.float32)
    return EmbeddingResult(vector=self.normalize(v), latency_ms=0.0, model_name=self.name,
                           input_type="text")


siglip_embed.SigLIPEmbedder.embed_text = old_padding_text
siglip_embed.SigLIPEmbedder.name = "siglip2_so400m_oldpadding"
r = B.run_benchmark("siglip")
print("ABLATION ndcg@10", r["aggregated"]["ndcg@10"]["mean"])
