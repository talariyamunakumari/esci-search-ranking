# src/metrics.py - NDCG@10 and MRR helpers
import numpy as np

def dcg_at_k(gains, k=10):
    gains = np.asarray(gains)[:k]
    return np.sum((2 ** gains - 1) / np.log2(np.arange(2, len(gains) + 2)))

def ndcg_at_k(gains_in_ranked_order, k=10):
    ideal = sorted(gains_in_ranked_order, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains_in_ranked_order, k) / idcg if idcg > 0 else 0.0

def rr(gains_in_ranked_order):
    for i, g in enumerate(gains_in_ranked_order, start=1):
        if g > 0:
            return 1.0 / i
    return 0.0

def evaluate(df_scored, score_col, k=10):
    ndcgs, rrs = [], []
    for _, g in df_scored.groupby("query_id"):
        ranked = g.sort_values(score_col, ascending=False)["gain"].tolist()
        ndcgs.append(ndcg_at_k(ranked, k))
        rrs.append(rr(ranked))
    return {"NDCG@10": np.mean(ndcgs), "MRR": np.mean(rrs)}