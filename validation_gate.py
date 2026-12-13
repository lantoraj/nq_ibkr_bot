"""
Institutional Anti-Overfitting Validation Gate for NQ / MNQ Strategies.

Ported from the ES Quantitative Research Suite (`es_validation_ga.py`) with
pure NumPy + stdlib math implementations so it runs identically in both local
research environments and slim production Docker containers (no scipy required).

Implemented checks:
  1. Ulcer Index, Martin Ratio, Sortino Ratio, Annualized Daily Sharpe
  2. Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR, Bailey & LdP 2014)
  3. Combinatorially Symmetric Cross-Validation (CPCV) & Probability of Backtest
     Overfitting (PBO, Bailey et al. 2017) with purge/embargo support
  4. Hansen (2005) Superior Predictive Ability (SPA) circular block bootstrap test
  5. Masters Monte Carlo Permutation Test (block sign-flip MCPT preserving vol clustering)
  6. `evaluate_deployment_gate(...)`: mandatory pre-deployment pass/fail gate
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's inverse normal CDF approximation (relative error < 1.15e-9)."""
    p = float(p)
    if p <= 0.0:
        return -float("inf")
    if p >= 1.0:
        return float("inf")
    if p == 0.5:
        return 0.0

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)

    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _sample_skew_and_kurtosis_raw(arr: np.ndarray) -> tuple[float, float]:
    """Unbiased sample skewness and Pearson raw kurtosis matching scipy.stats(bias=False)."""
    n = len(arr)
    if n < 3:
        return 0.0, 3.0
    mu = float(np.mean(arr))
    diff = arr - mu
    m2 = float(np.mean(diff ** 2))
    if m2 <= 1e-18:
        return 0.0, 3.0
    m3 = float(np.mean(diff ** 3))
    g1 = m3 / (m2 ** 1.5)
    skew = math.sqrt(n * (n - 1.0)) / (n - 2.0) * g1

    if n < 4:
        return skew, 3.0
    m4 = float(np.mean(diff ** 4))
    g2 = m4 / (m2 ** 2) - 3.0
    kurt_excess = ((n - 1.0) / ((n - 2.0) * (n - 3.0))) * ((n + 1.0) * g2 + 6.0)
    return skew, kurt_excess + 3.0


def _rankdata_average(arr: np.ndarray) -> np.ndarray:
    """1-based average ranks matching scipy.stats.rankdata(method='average')."""
    x = np.asarray(arr, dtype=float)
    n = len(x)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = _rankdata_average(a)
    rb = _rankdata_average(b)
    ra_c = ra - np.mean(ra)
    rb_c = rb - np.mean(rb)
    denom = float(np.sqrt(np.sum(ra_c ** 2) * np.sum(rb_c ** 2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(ra_c * rb_c) / denom)


def compute_ulcer_and_martin(
    daily_pnl: np.ndarray,
    annual_days: int = 252,
    capital_usd: float = 5000.0,
) -> dict:
    """Compute daily Sharpe, Sortino, Ulcer Index, and Martin Ratio from daily PnL USD."""
    arr = np.asarray(daily_pnl, dtype=float)
    n = len(arr)
    if n == 0:
        return {
            "net": 0.0,
            "max_dd": 0.0,
            "ulcer_usd": 0.0,
            "ulcer_pct": 0.0,
            "martin_ratio": 0.0,
            "sh_daily": 0.0,
            "sortino": 0.0,
        }

    eq = np.cumsum(arr)
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd_usd = np.maximum(0.0, pk - eq)
    max_dd = float(np.max(dd_usd))

    ui_usd = float(np.sqrt(np.mean(dd_usd ** 2)))
    ui_pct = 100.0 * ui_usd / max(1.0, capital_usd)

    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sh_daily = float(mean_d / sd_d * np.sqrt(annual_days)) if sd_d > 1e-12 else 0.0

    neg = np.minimum(arr, 0.0)
    downside_dev = float(np.sqrt(np.mean(neg ** 2)))
    sortino = float(mean_d / downside_dev * np.sqrt(annual_days)) if downside_dev > 1e-12 else 0.0

    martin_ratio = float((mean_d * annual_days) / max(25.0, ui_usd))

    return {
        "net": round(float(eq[-1]), 2),
        "max_dd": round(max_dd, 2),
        "ulcer_usd": round(ui_usd, 2),
        "ulcer_pct": round(ui_pct, 3),
        "martin_ratio": round(martin_ratio, 4),
        "sh_daily": round(sh_daily, 4),
        "sortino": round(sortino, 4),
    }


def compute_psr_dsr(
    daily_pnl: np.ndarray,
    n_trials: int,
    sr_std_trials: Optional[float] = None,
    annual_days: int = 252,
) -> dict:
    """Compute Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR, Bailey & LdP 2014)."""
    arr = np.asarray(daily_pnl, dtype=float)
    T = len(arr)
    N = max(1, int(n_trials))
    if T < 20:
        return {
            "T": int(T),
            "n_trials": N,
            "sr_daily": 0.0,
            "sr_ann": 0.0,
            "sr0_ann": 0.0,
            "psr": 0.0,
            "dsr": 0.0,
            "skew": 0.0,
            "kurt_raw": 3.0,
        }

    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1))
    if sd_d <= 1e-12:
        return {
            "T": int(T),
            "n_trials": N,
            "sr_daily": 0.0,
            "sr_ann": 0.0,
            "sr0_ann": 0.0,
            "psr": 0.0,
            "dsr": 0.0,
            "skew": 0.0,
            "kurt_raw": 3.0,
        }

    sr_d = mean_d / sd_d
    sr_ann = sr_d * math.sqrt(annual_days)
    g3, k_raw = _sample_skew_and_kurtosis_raw(arr)
    if not np.isfinite(g3):
        g3 = 0.0
    if not np.isfinite(k_raw):
        k_raw = 3.0

    sr_var = (1.0 - g3 * sr_d + ((k_raw - 1.0) / 4.0) * (sr_d ** 2)) / max(1, T - 1)
    sr_var = max(1e-12, sr_var)
    sr_se = math.sqrt(sr_var)

    psr = _norm_cdf(sr_d / sr_se)

    if N <= 1:
        sr0_d = 0.0
    else:
        emc = 0.5772156649015329
        p1 = min(1.0 - 1e-12, max(0.5, 1.0 - 1.0 / N))
        p2 = min(1.0 - 1e-12, max(0.5, 1.0 - 1.0 / (N * math.e)))
        z_max = (1.0 - emc) * _norm_ppf(p1) + emc * _norm_ppf(p2)
        if sr_std_trials is not None and sr_std_trials > 1e-9:
            sr_std_d = float(sr_std_trials) / math.sqrt(annual_days)
        else:
            sr_std_d = 1.0 / math.sqrt(max(1, T - 1))
        sr0_d = float(sr_std_d * z_max)

    dsr = _norm_cdf((sr_d - sr0_d) / sr_se)

    return {
        "T": int(T),
        "n_trials": int(N),
        "sr_daily": round(sr_d, 5),
        "sr_ann": round(sr_ann, 4),
        "sr0_ann": round(float(sr0_d * math.sqrt(annual_days)), 4),
        "psr": round(psr, 4),
        "dsr": round(dsr, 4),
        "skew": round(g3, 3),
        "kurt_raw": round(k_raw, 3),
    }


def _col_sharpe_ann(M: np.ndarray, annual_days: int = 252) -> np.ndarray:
    if M.shape[0] < 3:
        return np.zeros(M.shape[1], dtype=float)
    mu = np.mean(M, axis=0)
    sd = np.std(M, axis=0, ddof=1)
    out = np.zeros(M.shape[1], dtype=float)
    valid = sd > 1e-12
    out[valid] = (mu[valid] / sd[valid]) * np.sqrt(annual_days)
    return out


def run_cpcv_pbo(
    trial_daily_matrix: np.ndarray,
    n_blocks: int = 10,
    k_test: int = 2,
    embargo_days: int = 2,
    annual_days: int = 252,
) -> dict:
    """Combinatorially Symmetric Cross-Validation (CSCV / CPCV) & PBO (Bailey et al. 2017)."""
    M = np.asarray(trial_daily_matrix, dtype=float)
    if M.ndim != 2:
        raise ValueError("trial_daily_matrix must be 2D (T_days, N_trials)")
    T, N = M.shape
    if N < 2 or T < n_blocks * 5:
        mean_oos = _col_sharpe_ann(M, annual_days=annual_days).tolist() if N >= 1 else []
        return {
            "applicable": False,
            "n_trials": int(N),
            "n_splits": 0,
            "pbo": None,
            "median_logit": None,
            "mean_oos_sh_of_is_winner": None,
            "pct_oos_pos_of_is_winner": None,
            "is_oos_rank_corr": None,
            "per_trial_mean_oos_sh": [round(float(x), 4) for x in mean_oos],
            "per_trial_pct_pos_splits": [0.0 for _ in range(N)],
        }

    blocks = np.array_split(np.arange(T), n_blocks)
    combos = list(itertools.combinations(range(n_blocks), k_test))

    logits: List[float] = []
    win_oos_sh: List[float] = []
    rank_corrs: List[float] = []
    oos_sh_rows: List[np.ndarray] = []

    for test_blocks in combos:
        test_mask = np.zeros(T, dtype=bool)
        for b in test_blocks:
            test_mask[blocks[b]] = True
        train_mask = ~test_mask
        if embargo_days > 0:
            for b in test_blocks:
                b_idx = blocks[b]
                if len(b_idx) == 0:
                    continue
                lo = max(0, int(b_idx[0]) - embargo_days)
                hi = min(T, int(b_idx[-1]) + 1 + embargo_days)
                train_mask[lo : int(b_idx[0])] = False
                train_mask[int(b_idx[-1]) + 1 : hi] = False

        if train_mask.sum() < 15 or test_mask.sum() < 10:
            continue

        sr_is = _col_sharpe_ann(M[train_mask], annual_days=annual_days)
        sr_oos = _col_sharpe_ann(M[test_mask], annual_days=annual_days)
        oos_sh_rows.append(sr_oos)

        j_star = int(np.argmax(sr_is))
        win_oos_sh.append(float(sr_oos[j_star]))

        ranks_0 = _rankdata_average(sr_oos) - 1.0
        omega = float(np.clip((ranks_0[j_star] + 0.5) / N, 1.0 / (2.0 * N), 1.0 - 1.0 / (2.0 * N)))
        logits.append(float(math.log(omega / (1.0 - omega))))

        if np.std(sr_is) > 1e-12 and np.std(sr_oos) > 1e-12:
            rc = _spearman_corr(sr_is, sr_oos)
            if np.isfinite(rc):
                rank_corrs.append(rc)

    if not oos_sh_rows:
        return {
            "applicable": False,
            "n_trials": int(N),
            "n_splits": 0,
            "pbo": None,
            "median_logit": None,
            "mean_oos_sh_of_is_winner": None,
            "pct_oos_pos_of_is_winner": None,
            "is_oos_rank_corr": None,
            "per_trial_mean_oos_sh": [0.0 for _ in range(N)],
            "per_trial_pct_pos_splits": [0.0 for _ in range(N)],
        }

    oos_mat = np.vstack(oos_sh_rows)
    logits_arr = np.asarray(logits, dtype=float)
    win_arr = np.asarray(win_oos_sh, dtype=float)

    return {
        "applicable": True,
        "n_trials": int(N),
        "n_splits": int(len(oos_sh_rows)),
        "pbo": round(float(np.mean(logits_arr < 0.0)), 4),
        "median_logit": round(float(np.median(logits_arr)), 4),
        "mean_oos_sh_of_is_winner": round(float(np.mean(win_arr)), 4),
        "pct_oos_pos_of_is_winner": round(float(np.mean(win_arr > 0.0) * 100.0), 1),
        "is_oos_rank_corr": round(float(np.mean(rank_corrs)) if rank_corrs else 0.0, 4),
        "per_trial_mean_oos_sh": [round(float(x), 4) for x in np.mean(oos_mat, axis=0)],
        "per_trial_pct_pos_splits": [round(float(x), 1) for x in (np.mean(oos_mat > 0.0, axis=0) * 100.0)],
    }


def run_hansen_spa(
    trial_daily_matrix: np.ndarray,
    n_boot: int = 1000,
    block_len: int = 5,
    seed: int = 42,
) -> dict:
    """Hansen (2005) Superior Predictive Ability test vs zero benchmark using circular block bootstrap."""
    D = np.asarray(trial_daily_matrix, dtype=float)
    if D.ndim == 1:
        D = D[:, None]
    T, K = D.shape
    if T < 20 or K < 1:
        return {"t_spa": 0.0, "p_spa_consistent": 1.0, "p_spa_upper": 1.0, "n_trials": int(K)}

    d_bar = np.mean(D, axis=0)
    Dc = D - d_bar[None, :]
    l_nw = min(block_len, max(1, T // 10))
    gamma0 = np.mean(Dc * Dc, axis=0)
    omega_sq = gamma0.copy()
    for lag in range(1, l_nw + 1):
        w = 1.0 - lag / (l_nw + 1.0)
        gam_lag = np.mean(Dc[lag:] * Dc[:-lag], axis=0)
        omega_sq += 2.0 * w * gam_lag
    omega_sq = np.maximum(omega_sq, gamma0 * 0.25)
    omega = np.sqrt(np.maximum(omega_sq, 0.0))

    active = omega > 1e-10
    if not np.any(active):
        return {"t_spa": 0.0, "p_spa_consistent": 1.0, "p_spa_upper": 1.0, "n_trials": int(K)}

    t_stats = np.zeros(K, dtype=float)
    t_stats[active] = np.sqrt(T) * d_bar[active] / omega[active]
    t_spa = float(max(0.0, np.max(t_stats)))

    log_log_t = max(1.0, math.log(max(3.0, math.log(max(4, T)))))
    thresh = -omega * np.sqrt((2.0 * log_log_t) / T)
    g_consistent = np.where(d_bar <= thresh, d_bar, 0.0)

    rng = np.random.default_rng(seed)
    D_ext = np.vstack([D, D[: block_len - 1]]) if block_len > 1 else D
    cs = np.vstack([np.zeros((1, K), dtype=float), np.cumsum(D_ext, axis=0)])
    block_sums = cs[block_len : block_len + T] - cs[:T]

    n_blocks = int(math.ceil(T / block_len))
    n_used = n_blocks * block_len

    boot_stats_c = np.empty(n_boot, dtype=float)
    boot_stats_u = np.empty(n_boot, dtype=float)
    batch = 200
    for start_b in range(0, n_boot, batch):
        cur = min(batch, n_boot - start_b)
        idx = rng.integers(0, T, size=(cur, n_blocks))
        boot_means = block_sums[idx].sum(axis=1) / float(n_used)
        centered = boot_means - d_bar[None, :]

        z_c = centered + g_consistent[None, :]
        z_u = centered

        st_c = np.zeros((cur, K), dtype=float)
        st_u = np.zeros((cur, K), dtype=float)
        st_c[:, active] = np.sqrt(T) * z_c[:, active] / omega[None, active]
        st_u[:, active] = np.sqrt(T) * z_u[:, active] / omega[None, active]

        boot_stats_c[start_b : start_b + cur] = np.maximum(0.0, np.max(st_c, axis=1))
        boot_stats_u[start_b : start_b + cur] = np.maximum(0.0, np.max(st_u, axis=1))

    p_c = float((1 + np.sum(boot_stats_c >= t_spa)) / (1 + n_boot)) if t_spa > 0.0 else 1.0
    p_u = float((1 + np.sum(boot_stats_u >= t_spa)) / (1 + n_boot)) if t_spa > 0.0 else 1.0

    return {
        "t_spa": round(t_spa, 3),
        "p_spa_consistent": round(p_c, 4),
        "p_spa_upper": round(p_u, 4),
        "n_trials": int(K),
    }


def run_mcpt_sign_perm(
    daily_pnl: np.ndarray,
    n_perm: int = 2000,
    block_len: int = 5,
    seed: int = 42,
    annual_days: int = 252,
) -> dict:
    """Monte Carlo block sign-flip permutation test preserving vol clustering (Masters MCPT)."""
    arr = np.asarray(daily_pnl, dtype=float)
    T = len(arr)
    if T < 15 or np.std(arr, ddof=1) <= 1e-12:
        return {"obs_sh": 0.0, "p_mcpt": 1.0, "perm_sh_95": 0.0, "n_perm": int(n_perm)}

    obs_sh = float(np.mean(arr) / np.std(arr, ddof=1) * math.sqrt(annual_days))
    blocks = [arr[i : i + block_len] for i in range(0, T, block_len)]
    b_sums = np.array([float(np.sum(b)) for b in blocks], dtype=float)
    sum_sq = float(np.sum(arr ** 2))

    rng = np.random.default_rng(seed)
    n_blk = len(blocks)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_blk))
    perm_sums = signs @ b_sums
    perm_means = perm_sums / float(T)
    perm_vars = np.maximum(1e-12, (sum_sq - float(T) * (perm_means ** 2)) / max(1, T - 1))
    perm_sh = (perm_means / np.sqrt(perm_vars)) * math.sqrt(annual_days)

    p_val = float((1 + np.sum(perm_sh >= obs_sh)) / (1 + n_perm))
    return {
        "obs_sh": round(obs_sh, 4),
        "p_mcpt": round(p_val, 4),
        "perm_sh_95": round(float(np.percentile(perm_sh, 95.0)), 3),
        "n_perm": int(n_perm),
    }


def trades_to_daily_pnl(
    trades_df: pd.DataFrame,
    all_dates: Optional[Sequence] = None,
    timezone: str = "America/New_York",
    time_col: str = "exit_time",
    pnl_col: str = "net_pnl_usd",
) -> np.ndarray:
    """Aggregate a trade log into a dense daily PnL array covering all trading dates."""
    daily_map: Dict[object, float] = {d: 0.0 for d in (all_dates or [])}
    if trades_df is not None and not trades_df.empty:
        ts_ser = pd.to_datetime(trades_df[time_col])
        if ts_ser.dt.tz is None:
            ts_ser = ts_ser.dt.tz_localize(timezone)
        else:
            ts_ser = ts_ser.dt.tz_convert(timezone)
        for d, pnl in zip(ts_ser.dt.date, trades_df[pnl_col].astype(float)):
            daily_map[d] = daily_map.get(d, 0.0) + float(pnl)
    if not daily_map:
        return np.array([], dtype=float)
    return np.array([daily_map[d] for d in sorted(daily_map.keys())], dtype=float)


def evaluate_deployment_gate(
    daily_pnl: np.ndarray,
    n_trials: int = 1,
    trial_daily_matrix: Optional[np.ndarray] = None,
    sr_std_trials: Optional[float] = None,
    min_dsr: float = 0.90,
    max_pbo: float = 0.25,
    max_mcpt_p: float = 0.05,
    max_spa_p: float = 0.05,
    n_perm: int = 2000,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Mandatory pre-deployment institutional validation gate.

    Returns a dictionary containing all metric blocks plus `passed: bool`
    and `failed_reasons: List[str]`.
    """
    arr = np.asarray(daily_pnl, dtype=float)
    if trial_daily_matrix is not None:
        M = np.asarray(trial_daily_matrix, dtype=float)
        if M.ndim == 1:
            M = M[:, None]
        effective_trials = max(int(n_trials), int(M.shape[1]))
        if sr_std_trials is None and M.shape[1] >= 2 and M.shape[0] >= 10:
            col_sh = _col_sharpe_ann(M)
            sr_std_trials = float(np.std(col_sh, ddof=1))
    else:
        M = None
        effective_trials = max(1, int(n_trials))

    martin = compute_ulcer_and_martin(arr)
    dsr_res = compute_psr_dsr(arr, n_trials=effective_trials, sr_std_trials=sr_std_trials)
    mcpt_res = run_mcpt_sign_perm(arr, n_perm=n_perm, seed=seed)
    cpcv_res = run_cpcv_pbo(M) if M is not None else {"applicable": False, "pbo": None}
    spa_res = (
        run_hansen_spa(M if M is not None else arr[:, None], n_boot=n_boot, seed=seed)
        if len(arr) >= 20
        else {"t_spa": 0.0, "p_spa_consistent": 1.0, "p_spa_upper": 1.0, "n_trials": 1}
    )

    failed_reasons: List[str] = []
    if dsr_res["dsr"] < min_dsr:
        failed_reasons.append(f"DSR {dsr_res['dsr']:.4f} < {min_dsr:.2f}")
    if cpcv_res.get("applicable") and cpcv_res.get("pbo") is not None and cpcv_res["pbo"] >= max_pbo:
        failed_reasons.append(f"PBO {cpcv_res['pbo']:.4f} >= {max_pbo:.2f}")
    if mcpt_res["p_mcpt"] >= max_mcpt_p:
        failed_reasons.append(f"MCPT p={mcpt_res['p_mcpt']:.4f} >= {max_mcpt_p:.2f}")
    if spa_res["p_spa_consistent"] >= max_spa_p:
        failed_reasons.append(f"Hansen SPA p={spa_res['p_spa_consistent']:.4f} >= {max_spa_p:.2f}")

    return {
        "passed": len(failed_reasons) == 0,
        "failed_reasons": failed_reasons,
        "martin": martin,
        "dsr": dsr_res,
        "mcpt": mcpt_res,
        "cpcv": cpcv_res,
        "spa": spa_res,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="NQ/MNQ Institutional Anti-Overfitting Validation Gate")
    parser.add_argument("--daily-csv", default="", help="Optional CSV with a 'pnl' (or 'net_pnl_usd') daily column")
    parser.add_argument("--n-trials", type=int, default=1, help="Number of optimization trials tested (default: 1)")
    parser.add_argument("--min-dsr", type=float, default=0.90)
    parser.add_argument("--max-pbo", type=float, default=0.25)
    parser.add_argument("--max-mcpt-p", type=float, default=0.05)
    parser.add_argument("--max-spa-p", type=float, default=0.05)
    parser.add_argument("--demo", action="store_true", help="Run a deterministic self-check on synthetic positive drift")
    args = parser.parse_args()

    if args.demo:
        rng = np.random.default_rng(42)
        daily = rng.normal(115.0, 220.0, size=252)
        trials = np.column_stack([daily, rng.normal(15.0, 260.0, size=252), rng.normal(-10.0, 260.0, size=252)])
        res = evaluate_deployment_gate(
            daily,
            n_trials=max(3, args.n_trials),
            trial_daily_matrix=trials,
            min_dsr=args.min_dsr,
            max_pbo=args.max_pbo,
            max_mcpt_p=args.max_mcpt_p,
            max_spa_p=args.max_spa_p,
        )
    elif args.daily_csv:
        df = pd.read_csv(args.daily_csv)
        col = "pnl" if "pnl" in df.columns else ("net_pnl_usd" if "net_pnl_usd" in df.columns else df.columns[-1])
        res = evaluate_deployment_gate(
            df[col].to_numpy(dtype=float),
            n_trials=args.n_trials,
            min_dsr=args.min_dsr,
            max_pbo=args.max_pbo,
            max_mcpt_p=args.max_mcpt_p,
            max_spa_p=args.max_spa_p,
        )
    else:
        parser.print_help()
        return 1

    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(_main())
