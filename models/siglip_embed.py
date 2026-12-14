"""SigLIP 2 SO400M adapter (local, open-source, frame-based).

This is an image-text model with no native video understanding. We embed videos by
sampling N frames and mean-pooling the frame embeddings, a baseline that shows the gap
between frame sampling and temporal video models.

The model is registry id `siglip2-so400m-patch14-384` at the commit the Mixpeek model
registry pins, run through minipeek's SigLIP embedder. That embedder pads query text to
64 tokens, as SigLIP was trained; the original adapter padded to the longest text in the
batch, which for a single query means no padding, and scored lower (see README).

Requires: pip install -r requirements.txt (minipeek, transformers, torch, Pillow).
GPU not needed; runs on CPU.
"""

import io
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import registry
from .base import BaseEmbedder, EmbeddingResult

try:
    from decord import VideoReader, cpu as decord_cpu
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False
    import cv2

REGISTRY_ID = "siglip2-so400m-patch14-384"


def extract_pil_frames(video_path: Path, num_frames: int = 8) -> list[Image.Image]:
    """Extract evenly-spaced frames as PIL Images."""
    if HAS_DECORD:
        vr = VideoReader(str(video_path), ctx=decord_cpu(0))
        total = len(vr)
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        frames = vr.get_batch(indices).asnumpy()
        return [Image.fromarray(f) for f in frames]
    else:
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        pil_frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                pil_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        return pil_frames


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")  # lossless, so the model sees the decoded frame
    return buf.getvalue()


class SigLIPEmbedder(BaseEmbedder):
    name = "siglip2_so400m"
    display_name = "SigLIP 2 SO400M (frame-avg)"
    dimensions = 1152
    is_api = False
    registry_id = REGISTRY_ID
    backend = "minipeek SiglipEmbedder (transformers)"

    def __init__(self, num_frames: int = 8):
        from minipeek.embed import SiglipEmbedder as MinipeekSiglip

        self.num_frames = num_frames
        print(f"Loading {REGISTRY_ID} at its registry-pinned commit through minipeek...")
        self.model = MinipeekSiglip(registry.snapshot(REGISTRY_ID))

    def embed_video(self, video_path: Path) -> EmbeddingResult:
        start = time.perf_counter()
        frames = extract_pil_frames(video_path, self.num_frames)
        frame_embeddings = self.model.image([_png(f) for f in frames])
        # Mean-pool frame embeddings into a single video vector
        vec = frame_embeddings.mean(axis=0)
        latency_ms = (time.perf_counter() - start) * 1000
        return EmbeddingResult(vector=self.normalize(vec), latency_ms=latency_ms,
                               model_name=self.name, input_type="video")

    def embed_text(self, text: str) -> EmbeddingResult:
        start = time.perf_counter()
        vec = self.model.text([text], role="query")[0].astype(np.float32)
        latency_ms = (time.perf_counter() - start) * 1000
        return EmbeddingResult(vector=self.normalize(vec), latency_ms=latency_ms,
                               model_name=self.name, input_type="text")
