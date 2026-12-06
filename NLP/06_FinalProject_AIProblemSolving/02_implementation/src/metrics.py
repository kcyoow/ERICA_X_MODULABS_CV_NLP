"""질문 ①의 지표: 순위 상관, 쌍 순서 맞힘, 오차, 부트스트랩 95% 구간, 벡터 단위 지표."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

TASTES = ["sweet", "sour", "bitter", "umami", "salty"]


def _clean(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = np.isfinite(pred) & np.isfinite(gt)
    return pred[ok], gt[ok]


def pearson(pred, gt) -> float:
    p, g = _clean(pred, gt)
    if len(p) < 3 or p.std() == 0 or g.std() == 0:
        return float("nan")
    return float(np.corrcoef(p, g)[0, 1])


def spearman(pred, gt) -> float:
    p, g = _clean(pred, gt)
    if len(p) < 3:
        return float("nan")
    return pearson(rankdata(p), rankdata(g))


def mae(pred, gt) -> float:
    p, g = _clean(pred, gt)
    return float(np.mean(np.abs(p - g))) if len(p) else float("nan")


def pairwise_acc(pred, gt, min_diff: float = 10.0) -> float:
    """정답 점수 차가 min_diff 이상인 쌍에서 예측 순서가 맞은 비율. 예측이 같으면 0.5."""
    p, g = _clean(pred, gt)
    i, j = np.triu_indices(len(g), k=1)
    keep = np.abs(g[i] - g[j]) >= min_diff
    if keep.sum() == 0:
        return float("nan")
    sg = np.sign(g[i][keep] - g[j][keep])
    sp = np.sign(p[i][keep] - p[j][keep])
    return float(np.mean(np.where(sp == 0, 0.5, sp == sg)))


def bootstrap_ci(fn, pred, gt, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    p, g = _clean(pred, gt)
    if len(p) < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        k = rng.integers(0, len(p), len(p))
        v = fn(p[k], g[k])
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n // 2:  # 예측이 거의 상수라 상관을 못 재는 경우
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def axis_report(pred, gt, with_mae: bool = True, n_boot: int = 2000) -> dict:
    p, g = _clean(pred, gt)
    lo, hi = bootstrap_ci(spearman, p, g, n=n_boot)
    out = {"n": len(p), "spearman": spearman(p, g), "sp_lo": lo, "sp_hi": hi,
           "pearson": pearson(p, g), "pair_acc": pairwise_acc(p, g)}
    out["mae"] = mae(p, g) if with_mae else float("nan")
    return out


def vector_report(P: np.ndarray, G: np.ndarray) -> dict:
    """한 음식의 맛 5개를 벡터로 볼 때: 가장 센 맛이 맞는지, 맛 모양(축 사이 상관)이 맞는지."""
    P, G = np.asarray(P, float), np.asarray(G, float)
    ok = np.isfinite(P).all(1) & np.isfinite(G).all(1)
    P, G = P[ok], G[ok]
    top = np.mean(P.argmax(1) == G.argmax(1)) if len(P) else float("nan")
    rs = [np.corrcoef(p, g)[0, 1] for p, g in zip(P, G) if p.std() > 0 and g.std() > 0]
    return {"n_vec": int(len(P)), "top_taste_acc": float(top), "profile_r": float(np.mean(rs)) if rs else float("nan")}
