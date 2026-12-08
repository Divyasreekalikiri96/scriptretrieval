"""Stage 7: Rigorous writer-independent evaluation for Method A and Method B retrieval."""

from typing import Dict, List, Optional, Sequence

import numpy as np

from src.models import postprocess_phoc_predictions
from src.phoc import PHOCConfig, encode_words, normalize_word_for_phoc


def evaluate_retrieval_predictions(
    query_vectors: np.ndarray,
    gallery_vectors: np.ndarray,
    query_words: Sequence[str],
    gallery_words: Sequence[str],
    exclude_self: bool = False,
    alnum_queries_only: bool = True,
    min_word_length: int = 2,
    max_queries: Optional[int] = None,
    batch_size: int = 256,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compute Precision@1, Precision@5, Precision@10, mAP, MRR, Recall@k, and exact rank stats.

    Metric definitions:
    - Precision@k: fraction of the top-k retrieved gallery images whose normalized lowercase
      transcription exactly matches the query's normalized lowercase transcription.
    - AP (Average Precision) for query q with R >= 1 relevant items in gallery:
      mean of Precision@k evaluated at every rank k where a relevant item is retrieved.
    - mAP: mean of AP across all evaluable queries (queries with R >= 1 relevant gallery items).
    - Exact-word rank: 1-indexed rank of the highest-ranked matching gallery item.
    """
    q_norm = postprocess_phoc_predictions(query_vectors, mode="raw_l2")
    g_norm = postprocess_phoc_predictions(gallery_vectors, mode="raw_l2")

    q_words_norm = np.array([normalize_word_for_phoc(w) for w in query_words])
    g_words_norm = np.array([normalize_word_for_phoc(w) for w in gallery_words])

    # Pre-count gallery occurrences for fast O(1) R lookup
    counts: Dict[str, int] = {}
    for w in g_words_norm:
        counts[w] = counts.get(w, 0) + 1

    candidate_indices: List[int] = []
    oov_count = 0
    for idx, w in enumerate(q_words_norm):
        if len(w) < min_word_length:
            continue
        if alnum_queries_only and not any(ch.isalnum() for ch in w):
            continue
        rel_total = counts.get(w, 0) - (1 if exclude_self else 0)
        if rel_total <= 0:
            oov_count += 1
            continue
        candidate_indices.append(idx)

    if not candidate_indices:
        return {
            "num_queries": 0,
            "oov_skipped": oov_count,
            "precision_at_1": 0.0,
            "precision_at_5": 0.0,
            "precision_at_10": 0.0,
            "map": 0.0,
            "mrr": 0.0,
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "recall_at_10": 0.0,
            "median_exact_rank": float("nan"),
            "mean_exact_rank": float("nan"),
            "mean_top1_similarity": 0.0,
            "mean_relevant_similarity": 0.0,
        }

    sel = np.array(candidate_indices, dtype=np.int64)
    if max_queries is not None and len(sel) > max_queries:
        rng = np.random.default_rng(random_state)
        sel = np.sort(rng.choice(sel, size=max_queries, replace=False))

    p1_all, p5_all, p10_all = [], [], []
    r1_all, r5_all, r10_all = [], [], []
    ap_all, rr_all, first_ranks = [], [], []
    top1_sims, rel_sims = [], []

    g_T = g_norm.T

    for start in range(0, len(sel), batch_size):
        batch_idx = sel[start : start + batch_size]
        sim_block = q_norm[batch_idx] @ g_T  # (B, G)

        if exclude_self:
            for row_i, orig_i in enumerate(batch_idx):
                if orig_i < sim_block.shape[1]:
                    sim_block[row_i, orig_i] = -np.inf

        for row_i, orig_i in enumerate(batch_idx):
            sims = sim_block[row_i]
            q_word = q_words_norm[orig_i]
            order = np.argsort(sims)[::-1]

            if exclude_self and orig_i < len(order):
                # Ensure excluded index stays at the very end if -inf
                valid_len = len(order) - 1
            else:
                valid_len = len(order)

            ordered_words = g_words_norm[order[:valid_len]]
            rel = (ordered_words == q_word).astype(np.float32)

            p1_all.append(float(rel[0]))
            p5_all.append(float(rel[:5].mean()))
            p10_all.append(float(rel[:10].mean()))

            pos = np.where(rel > 0.5)[0]
            first_rank = int(pos[0]) + 1
            first_ranks.append(first_rank)
            rr_all.append(1.0 / first_rank)
            r1_all.append(1.0 if first_rank <= 1 else 0.0)
            r5_all.append(1.0 if first_rank <= 5 else 0.0)
            r10_all.append(1.0 if first_rank <= 10 else 0.0)

            prec_at_hits = np.arange(1, len(pos) + 1, dtype=np.float32) / (pos + 1)
            ap_all.append(float(prec_at_hits.mean()))

            top1_sims.append(float(sims[order[0]]))
            rel_sims.append(float(sims[order[pos]].mean()))

    return {
        "num_queries": int(len(sel)),
        "oov_skipped": int(oov_count),
        "precision_at_1": float(np.mean(p1_all)),
        "precision_at_5": float(np.mean(p5_all)),
        "precision_at_10": float(np.mean(p10_all)),
        "map": float(np.mean(ap_all)),
        "mrr": float(np.mean(rr_all)),
        "recall_at_1": float(np.mean(r1_all)),
        "recall_at_5": float(np.mean(r5_all)),
        "recall_at_10": float(np.mean(r10_all)),
        "median_exact_rank": float(np.median(first_ranks)),
        "mean_exact_rank": float(np.mean(first_ranks)),
        "mean_top1_similarity": float(np.mean(top1_sims)),
        "mean_relevant_similarity": float(np.mean(rel_sims)),
    }


def evaluate_typed_text_retrieval(
    gallery_phoc: np.ndarray,
    gallery_words: Sequence[str],
    phoc_config: PHOCConfig,
    query_words: Optional[Sequence[str]] = None,
    min_word_length: int = 2,
    max_queries: Optional[int] = 1000,
) -> Dict[str, float]:
    """Method A evaluation: query with unique typed strings against unseen-writer gallery PHOCs."""
    if query_words is None:
        unique_words = sorted(
            {
                normalize_word_for_phoc(w)
                for w in gallery_words
                if len(normalize_word_for_phoc(w)) >= min_word_length
                and any(c.isalnum() for c in w)
            }
        )
    else:
        unique_words = [normalize_word_for_phoc(w) for w in query_words]

    query_phocs = encode_words(unique_words, phoc_config).astype(np.float32)
    return evaluate_retrieval_predictions(
        query_vectors=query_phocs,
        gallery_vectors=gallery_phoc,
        query_words=unique_words,
        gallery_words=gallery_words,
        exclude_self=False,
        alnum_queries_only=True,
        min_word_length=min_word_length,
        max_queries=max_queries,
    )
