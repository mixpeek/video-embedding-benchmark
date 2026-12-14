# Video Embedding Model Benchmark: Retrieval Quality for Information Retrieval

A head-to-head comparison of multimodal embedding models for text-to-video retrieval, tested on a standardized dataset with reproducible IR metrics.

## Results (6 of 7 models — Nova pending)

| Model | Dims | NDCG@5 | NDCG@10 | R@1 | R@5 | MRR | mAP@10 | Latency (ms) | Vec Size |
|-------|------|--------|---------|-----|-----|-----|--------|-------------|----------|
| **SigLIP 2 SO400M (frame-avg)**† | 1152 | 0.707 | **0.794** | 0.242 | 0.696 | 0.983 | **0.747** | 14808 (CPU) | 4,608 B |
| **Gemini Embedding 2** | 3072 | 0.671 | 0.764 | 0.200 | 0.679 | 0.896 | 0.702 | 2094 | 12,288 B |
| **Twelve Labs Marengo 2.7**\* | 1024 | **0.721** | 0.760 | **0.250** | **0.743** | **1.000** | 0.737 | 18148 | 4,096 B |
| **Mixedbread Wholembed v3**\*\* | ColBERT | 0.644 | 0.757 | 0.216 | 0.649 | 0.932 | 0.688 | 500 | N/A |
| X-CLIP Base (temporal)† | 512 | 0.325 | 0.486 | 0.067 | 0.371 | 0.520 | 0.349 | 3259 (CPU) | 2,048 B |
| InternVideo2-Stage2 6B | 768 | 0.186 | 0.302 | 0.046 | 0.237 | 0.405 | 0.170 | 24817 | 3,072 B |

\* *Marengo results based on 34/60 queries (56%) due to Twelve Labs free-tier daily rate limit (50 req/day). Full results pending re-run.*
\*\* *Mixedbread results based on 37/60 queries (62%) due to rate limiting. Uses Stores API (ColBERT-style late interaction) — no single embedding vector.*

† *SigLIP 2 and X-CLIP re-run December 2026 at the weights the [Mixpeek model registry](https://mixpeek.com/models) pins, on CPU (Apple M3 Ultra), so their latency is not comparable with the GPU and API rows. SigLIP 2 now runs through [minipeek](https://github.com/mixpeek/minipeek)'s SigLIP embedder, which pads query text to 64 tokens as SigLIP was trained. The August adapter padded to the longest text in the batch, which for a single query means no padding, and scored NDCG@10 0.325. Run the old way on the same pinned weights it scores 0.316 ([results/audit/siglip_padding_ablation.py](results/audit/siglip_padding_ablation.py)), so the padding accounts for the change. X-CLIP moved from 0.470 to 0.486 at the pinned commit.*

*Gemini row re-run August 2026. The key exposes three Gemini embedding ids, but on video they reduce to this one row: `gemini-embedding-2-preview` returns byte-identical embeddings to `gemini-embedding-2` (cosine 1.0), and `gemini-embedding-001` is text-only and cannot embed video. Evidence and coverage in [results/GEMINI-GENERATIONS.md](results/GEMINI-GENERATIONS.md).*

**Key takeaways:**
- With its text encoded as it was trained, open-weights SigLIP 2 SO400M, averaging 8 frames, has the highest NDCG@10 (0.794) and mAP@10 (0.747) here, ahead of the three API models, which cluster at 0.757 to 0.764. The clips are short (10 s or less) and visually distinct, which suits frame sampling; this set does not show how it holds on longer or more temporal video
- Marengo's perfect MRR means the correct video was *always* ranked #1 across all 34 evaluated queries — remarkable for a video-specialist model
- Mixedbread Wholembed v3 is a strong third at NDCG@10=0.757 with perfect MRR on hard negatives (1.000) — its ColBERT-style late interaction works well for video
- X-CLIP (0.486), with temporal cross-frame attention, scores well below frame-averaged SigLIP 2 on this set
- InternVideo2 6B underperforms despite being 12x larger than X-CLIP — its Stage2 checkpoint is optimized for multimodal pretraining, not zero-shot retrieval
- Preprocessing details move results more than architecture here: SigLIP 2's text padding alone took it from last to first among the scored rows
- Latency varies widely: API models from 2 s (Gemini) to 18 s (Marengo, API processing); the December local rows are CPU-only. Mixedbread query latency is 500ms but requires upfront video upload
- Mixedbread's Stores-based approach is architecturally different — you upload videos once and search via API, no embedding vectors to manage

**Pending:** Amazon Nova Multimodal (need Bedrock model access). Marengo re-run for remaining 26 queries after rate limit reset.

## Models Under Test

| # | Model | Provider | Dims | Video Native | Type | Status | Registry id |
|---|-------|----------|------|-------------|------|--------|-------------|
| 1 | **Gemini Embedding 2** | Google | 768–3072 (Matryoshka) | Yes | API | Done | [gemini-embedding-2](https://mixpeek.com/models/gemini-embedding-2) |
| 2 | **Twelve Labs Marengo 2.7** | Twelve Labs | 1024 | Yes | API | Partial (34/60 queries) | not listed |
| 3 | **Mixedbread Wholembed v3** | Mixedbread | ColBERT (late interaction) | Yes | API (Stores) | Partial (37/60 queries) | not listed |
| 4 | **X-CLIP Base** | Microsoft | 512 | Yes (cross-frame attn) | Open-source | Done | [xclip-base-patch32](https://mixpeek.com/models/xclip-base-patch32) |
| 5 | **Amazon Nova Multimodal** | Amazon (Bedrock) | 256–3072 (Matryoshka) | Yes | API | Pending (need Bedrock) | not listed |
| 6 | **SigLIP 2 SO400M** | Google (open) | 1152 | No (frame-avg baseline) | Open-source | Done | [siglip2-so400m-patch14-384](https://mixpeek.com/models/siglip2-so400m-patch14-384) |
| 7 | **InternVideo2-Stage2 6B** | OpenGVLab | 768 | Yes (temporal ViT) | Open-source | Done | [internvideo2-stage2-6b](https://mixpeek.com/models/internvideo2-stage2-6b) |

### Why These Models

- **Gemini Embedding 2**: Launched March 2026. First model to unify text, image, video, audio, and documents in one embedding space. The new standard.
- **Twelve Labs Marengo 3.0**: Purpose-built for video. Claims 78.5% composite vs. Nova's 61.8%. Handles 4K and 4-hour videos. The specialist.
- **Mixedbread Wholembed v3**: ColBERT-style late-interaction retrieval. Uses Stores API — upload videos, search with text. No single embedding vector; retrieval is done server-side.
- **X-CLIP Base**: Microsoft's video-text contrastive model. Extends CLIP with cross-frame temporal attention. Best open-source model with true temporal understanding.
- **Amazon Nova**: AWS's five-modality model on Bedrock. The enterprise default.
- **SigLIP 2 SO400M**: Open-source image-text encoder with no video understanding; it mean-pools 8 frames. Included as a baseline for what ignoring temporal structure costs. On these short clips it costs nothing measurable (see the note under Results).
- **InternVideo2-Stage2 6B**: OpenGVLab's video foundation model. Contrastive video-text pretraining with temporal ViT backbone + BERT-large text encoder. The largest open-source model in this benchmark.

## Dataset

20 CC0 videos from Pexels (640x360, 24fps, ≤10s, H.264), normalized with ffmpeg:

| Category | Videos | Content |
|----------|--------|---------|
| Sports | 4 | Basketball, soccer, swimming, running |
| Cooking | 4 | Chopping, stirring, pouring, plating |
| Nature | 4 | Waterfall, ocean, forest, birds |
| Urban | 4 | Traffic, pedestrians, construction, skyline |
| Technology | 4 | Typing, soldering, 3D printing, robotics |

60 text queries with **graded relevance** (following BEIR/MTEB conventions):
- **relevance=2**: Exact match (query describes this specific video)
- **relevance=1**: Partial match (query describes the category)
- **relevance=0**: Irrelevant (implicit)

Three query types per video:
1. **Exact** — "A person chopping vegetables with a knife on a cutting board"
2. **Partial** — "Someone preparing food in a kitchen"
3. **Hard negative** — semantically adjacent but wrong domain (e.g., "A technician carefully assembling small electronic parts by hand" for a cooking video)

### Downloading

```bash
python download_dataset.py  # No API key needed — uses direct Pexels CDN links
```

## Metrics

Following standard IR evaluation (BEIR, MTEB):

- **NDCG@K** — Normalized Discounted Cumulative Gain with graded relevance (primary metric)
- **Recall@K** — Fraction of relevant docs retrieved in top K
- **MRR** — Mean Reciprocal Rank of first relevant result
- **mAP@10** — Mean Average Precision at 10
- **Latency** — Embedding time per video (median, p95)
- **Storage** — Bytes per embedding vector (float32)

## Model identity

Each adapter names its model by its id in the [Mixpeek model registry](https://mixpeek.com/models)
(`models/registry.py`), which pins the Hugging Face repo and commit for open weights, the API name for
hosted models, and the preprocessing each model expects. Open-weights models load at that pinned commit,
and every `results/<model>.json` records `model_info.model`: the registry id, its page, the exact
weights and what ran them. SigLIP 2 runs through [minipeek](https://github.com/mixpeek/minipeek)'s
SigLIP embedder. Marengo, Wholembed v3 and Nova are not in the registry and record `registry_id: null`.
The InternVideo2 row predates the pin and was not re-run.

## Running the Benchmark

### Prerequisites

```bash
pip install -r requirements.txt
```

### API Keys (only for API models)

```bash
export GEMINI_API_KEY="..."            # Gemini Embedding 2
export TWELVE_LABS_API_KEY="..."       # Marengo 3.0
export AWS_ACCESS_KEY_ID="..."         # Nova (Bedrock)
export AWS_SECRET_ACCESS_KEY="..."
export AWS_DEFAULT_REGION="us-east-1"
export MIXEDBREAD_API_KEY="..."        # Wholembed v3
```

X-CLIP and SigLIP 2 run locally (MPS/CUDA/CPU). The local adapters use transformers 4.x: under
transformers 5, `get_image_features` returns an output object rather than a tensor, which both the
adapters and minipeek's SigLIP embedder (at the pinned commit) expect.

### Run

```bash
# Download dataset (no API key needed)
python download_dataset.py

# Run individual models
python benchmark.py --model gemini
python benchmark.py --model marengo
python benchmark.py --model xclip
python benchmark.py --model nova
python benchmark.py --model siglip
python benchmark.py --model mixedbread

# Run all
python benchmark.py --all

# Generate comparison report
python report.py
```

Results are written to `results/` as JSON + `results/COMPARISON.md`.

## Detailed Results by Query Type

### Exact Match (text describes a specific video)

| Model | NDCG@1 | NDCG@5 | R@1 | R@5 | MRR |
|-------|--------|--------|-----|-----|-----|
| SigLIP 2 (frame-avg)† | 0.633 | 0.689 | 0.225 | 0.688 | 0.950 |
| Marengo 2.7\* | 0.556 | 0.662 | 0.250 | 0.667 | 1.000 |
| Gemini Embedding 2 | 0.600 | 0.652 | 0.200 | 0.600 | 0.887 |
| Mixedbread Wholembed v3\*\* | 0.564 | 0.630 | 0.231 | 0.615 | 0.962 |
| X-CLIP Base† | 0.267 | 0.372 | 0.100 | 0.412 | 0.605 |
| InternVideo2 6B | 0.050 | 0.176 | 0.037 | 0.263 | 0.396 |

### Hard Negative (adjacent domain — model should NOT be confused)

| Model | NDCG@1 | NDCG@5 | R@5 | MRR |
|-------|--------|--------|-----|-----|
| Marengo 2.7\* | 1.000 | 0.846 | 0.841 | 1.000 |
| SigLIP 2 (frame-avg)† | 1.000 | 0.811 | 0.750 | 1.000 |
| Mixedbread Wholembed v3\*\* | 1.000 | 0.802 | 0.750 | 1.000 |
| Gemini Embedding 2 | 0.800 | 0.790 | 0.800 | 0.900 |
| X-CLIP Base† | 0.200 | 0.322 | 0.350 | 0.467 |
| InternVideo2 6B | 0.200 | 0.220 | 0.250 | 0.423 |

Marengo, Mixedbread and SigLIP 2 all reach perfect NDCG@1 and MRR on hard negatives, so none was fooled by an adjacent-domain query. Gemini is close behind at 0.900 MRR.

† *Re-run December 2026; see the note under Results.*

\* *Marengo: partial results — 34/60 queries evaluated.*
\*\* *Mixedbread: partial results — 37/60 queries evaluated. Uses Stores-based retrieval (ColBERT-style).*

## Cost Comparison

| Model | Pricing Model | Est. Cost / 1000 Videos |
|-------|--------------|------------------------|
| Gemini Embedding 2 | Free tier (1K/day), then per-token | ~$0 (free tier) |
| Marengo 3.0 | $0.033/min | ~$5–15 |
| Mixedbread Wholembed v3 | Free tier, then per-token | ~$0 (free tier) |
| X-CLIP Base | Self-hosted | GPU/CPU cost only |
| Nova Multimodal | Bedrock per-token | ~$2–8 |
| SigLIP 2 | Self-hosted | GPU/CPU cost only |

## Methodology Notes

- All embeddings L2-normalized to unit vectors; retrieval uses cosine similarity
- Random seed fixed at 42 for reproducibility
- Videos normalized to uniform specs (640x360, 24fps, 10s max, H.264) to control for input variation
- SigLIP 2 samples 8 frames uniformly and mean-pools frame embeddings; query text is padded to 64 tokens (max_length), as SigLIP was trained
- X-CLIP samples 8 frames with cross-frame temporal attention
- Gemini processes the full video natively via file upload
- Marengo processes the full video natively via file upload (purpose-built video model)
- InternVideo2 samples 4 frames with temporal ViT backbone + BERT-large text encoder (6B params, CPU inference)
- Mixedbread uses Stores API (ColBERT-style late interaction) — videos uploaded once, retrieval via search endpoint. No single embedding vector; ranking done server-side
- Graded relevance (NDCG) is the primary metric because binary relevance (R@K) doesn't capture partial matches

## License

Benchmark code: MIT. Videos: CC0 (Pexels). Model weights subject to their respective licenses.
