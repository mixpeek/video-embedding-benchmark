# Gemini embedding generations on the video benchmark (MAR-106)

The key exposes three Gemini embedding model ids: `gemini-embedding-001`,
`gemini-embedding-2`, and `gemini-embedding-2-preview`. On the video retrieval
benchmark they collapse to **one scoreable data point**, and the two facts
below are measured, not assumed.

## gemini-embedding-001 is text-only

It cannot embed video. Handing `embed_content` a video file returns
`400 INVALID_ARGUMENT: "The text content is empty"`, because the model reads
only text and finds none. It is excluded from the video table for that reason,
not omitted by choice. Scoring it would require embedding a text description of
each clip instead of the clip, which is a different task and would break the
same-dataset, same-input comparison the rest of the table holds to.

## gemini-embedding-2-preview is an alias of gemini-embedding-2

The two ids return the identical embedding. On the same video their vectors have
cosine 1.000000 and a max absolute element difference of 0.0, and every one of
the 60 per-query metric rows matches exactly. So `-preview` is the same weights
as the GA model, and the benchmark shows a single `Gemini Embedding 2` row.
`results/audit/gemini_embedding_2_preview.json` is kept as the audit record of
that equivalence, not as a second measurement.

## What got scored

`gemini-embedding-2` (model id `gemini-embedding-2`), the video-capable Gemini
embedding generation. Re-run August 2026 on the committed 20-video, 60-query
dataset with full coverage and zero errors.

| | value |
|---|---|
| videos embedded | 20 / 20 |
| queries embedded | 60 / 60 |
| dimensions | 3072 (12,288 bytes, float32) |
| NDCG@5 | 0.671 |
| NDCG@10 | 0.764 |
| Recall@1 | 0.200 |
| Recall@5 | 0.679 |
| MRR | 0.896 |
| mAP@10 | 0.702 |
| video-embed latency | 2094 ms median, 2789 ms p95 |
| errors | 0 |

The competitor rows (Marengo, Mixedbread, SigLIP 2, X-CLIP, InternVideo2) are
from the March 2026 initial release on the same dataset. API-served models can
drift between run dates, which is the standard caveat the README already carries
for the rate-limited runs; the Gemini number here is the August re-run.
