import numpy as np
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, bin_edges: np.ndarray, eps: float = 1e-6) -> float:
    """Population Stability Index using reference-defined bin edges."""
    edges = np.asarray(bin_edges, dtype=np.float64)
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, None)
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_drift(
    ref_values: np.ndarray,
    cur_values: np.ndarray,
    bin_edges: np.ndarray,
    alpha: float = 0.01,
    psi_threshold: float = 0.2,
) -> dict:
    """Evaluate drift with two-sample KS test and PSI. Alert if p < 0.01 or PSI > 0.2."""
    ks = ks_2samp(ref_values, cur_values)
    psi = compute_psi(ref_values, cur_values, bin_edges)
    alert = bool(ks.pvalue < alpha or psi > psi_threshold)
    reasons = []
    if ks.pvalue < alpha:
        reasons.append(f"KS p={ks.pvalue:.3e} < {alpha}")
    if psi > psi_threshold:
        reasons.append(f"PSI={psi:.4f} > {psi_threshold}")
    return {
        "ks_stat": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "psi": float(psi),
        "alert": alert,
        "reasons": reasons,
        "ref_mean": float(np.mean(ref_values)),
        "cur_mean": float(np.mean(cur_values)),
        "ref_std": float(np.std(ref_values)),
        "cur_std": float(np.std(cur_values)),
    }
