import numpy as np


def _validate(probs: np.ndarray, targets: np.ndarray):
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets)
    if (
        y.ndim != 1
        or len(y) == 0
        or p.shape != (len(y), 5)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(1), 1.0, atol=1e-5, rtol=1e-4)
        or not np.isin(y, np.arange(5)).all()
    ):
        raise ValueError("Expected finite Nx5 probabilities and grade vector in 0..4.")
    return p / p.sum(1, keepdims=True), y.astype(np.int64)


def _encode_groups(groups, n: int) -> np.ndarray:
    if groups is None:
        return np.arange(n)
    g = np.asarray(groups)
    if g.shape != (n,):
        raise ValueError("Invalid group vector.")
    return np.unique(g, return_inverse=True)[1].reshape(-1)


def directional_scores(probs: np.ndarray, gamma: float = 1.75):
    anchor = probs.argmax(1)
    j = np.arange(5)[None, :]
    left = np.cumsum(np.where(j <= anchor[:, None], probs, 0.0)[:, ::-1], axis=1)[:, ::-1]
    right = np.cumsum(np.where(j >= anchor[:, None], probs, 0.0), axis=1)
    scores = np.zeros_like(probs)
    scores[:, :-1] += gamma * left[:, 1:]
    scores[:, 1:] += right[:, :-1]
    return np.minimum(scores, 1.0), anchor


def _calibrate_validated(p: np.ndarray, y: np.ndarray, gamma: float, severity_weight: int, budget: float) -> float:
    s, anchor = directional_scores(p, gamma)
    scores = s[np.arange(len(y)), y]
    weights = np.where((y >= 3) & (y > anchor), severity_weight, 1)
    allowed = int(np.floor((len(scores) + 1) * budget + 1e-12)) - severity_weight
    if allowed < 0:
        return 1.0
    order = np.argsort(scores)[::-1]
    idx = np.searchsorted(np.cumsum(weights[order]), allowed, side="right")
    return float(scores[order[idx]]) if idx < len(order) else 0.0


def calibrate_threshold(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    gamma: float = 1.75,
    severity_weight: int = 3,
    budget: float = 0.10,
) -> float:
    p, y = _validate(probs_cal, y_cal)
    return _calibrate_validated(p, y, gamma, severity_weight, budget)


def predict_intervals(probs: np.ndarray, threshold: float, gamma: float = 1.75):
    s, _ = directional_scores(probs, gamma)
    keep = s <= threshold
    low = keep.argmax(1)
    high = 4 - keep[:, ::-1].argmax(1)
    return low, high


def _pct(num: int, den: int):
    return 100.0 * int(num) / int(den) if den else None


def triage_metrics(y: np.ndarray, low: np.ndarray, high: np.ndarray, severity_weight: int = 3) -> dict:
    severe = y >= 3
    g4 = y == 4
    n_sev = int(severe.sum())
    above = y > high
    miss = int((above & severe).sum())
    err = int((above | (y < low)).sum())
    size = high - low + 1
    flags = high >= 3
    fn = int((severe & ~flags).sum())
    n = len(y)
    return {
        "risk": float((err + (severity_weight - 1) * miss) / n),
        "coverage_pct": _pct(n - err, n),
        "avg_width": float(size.mean()),
        "full_pct": _pct(int((size == 5).sum()), n),
        "severe_underestimation_pct": _pct(miss, n_sev),
        "missed_referral_pct": _pct(fn, n_sev),
        "g4_coverage_pct": _pct(int((g4 & (high == 4)).sum()), int(g4.sum())),
        "non_severe_review_pct": _pct(int((flags & ~severe).sum()), n - n_sev),
    }


def evaluate_triage(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    gamma: float = 1.75,
    severity_weight: int = 3,
    budget: float = 0.10,
) -> dict:
    pc, yc = _validate(probs_cal, y_cal)
    pt, yt = _validate(probs_test, y_test)

    lam_sym = _calibrate_validated(pc, yc, gamma=1.0, severity_weight=severity_weight, budget=budget)
    lam_dir = _calibrate_validated(pc, yc, gamma=gamma, severity_weight=severity_weight, budget=budget)

    lo_sym, hi_sym = predict_intervals(pt, lam_sym, gamma=1.0)
    lo_dir, hi_dir = predict_intervals(pt, lam_dir, gamma=gamma)

    res_sym = triage_metrics(yt, lo_sym, hi_sym, severity_weight)
    res_dir = triage_metrics(yt, lo_dir, hi_dir, severity_weight)
    res_sym["threshold"] = lam_sym
    res_dir["threshold"] = lam_dir

    sym_scores, _ = directional_scores(pt, gamma=1.0)
    target_width_sum = int((hi_dir - lo_dir + 1).sum())
    uniq, counts = np.unique(sym_scores, return_counts=True)
    best_idx = int(np.abs(np.cumsum(counts) - target_width_sum).argmin())
    lam_matched = float(uniq[best_idx])
    lo_m, hi_m = predict_intervals(pt, lam_matched, gamma=1.0)
    res_matched = triage_metrics(yt, lo_m, hi_m, severity_weight)
    res_matched["threshold"] = lam_matched
    res_matched["dir_lower_upper_n"] = int((hi_dir < hi_m).sum())

    return {
        "symmetric": res_sym,
        "directional": res_dir,
        "width_matched_symmetric": res_matched,
    }


def local_recalibrate(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    groups_cal=None,
    budgets=(50, 100, 200),
    gamma: float = 1.75,
    severity_weight: int = 3,
    risk_budget: float = 0.10,
    n_draws: int = 20,
    seed: int = 42,
) -> dict:
    pc, yc = _validate(probs_cal, y_cal)
    pt, yt = _validate(probs_test, y_test)
    groups = _encode_groups(groups_cal, len(yc))
    sizes = np.bincount(groups)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(sizes)) for _ in range(n_draws)]

    out = {}
    for b in sorted({min(int(x), len(yc)) for x in budgets}):
        rows = []
        for perm in orders:
            selected = perm[np.cumsum(sizes[perm]) <= b]
            if not len(selected):
                continue
            mask = np.isin(groups, selected)
            lam = _calibrate_validated(pc[mask], yc[mask], gamma=gamma, severity_weight=severity_weight, budget=risk_budget)
            lo, hi = predict_intervals(pt, lam, gamma=gamma)
            rows.append(triage_metrics(yt, lo, hi, severity_weight))
        if rows:
            agg = {}
            for k in rows[0]:
                vals = [r[k] for r in rows if r[k] is not None]
                agg[k] = float(np.mean(vals)) if vals else None
            out[str(b)] = agg
        else:
            out[str(b)] = {}
    return out
