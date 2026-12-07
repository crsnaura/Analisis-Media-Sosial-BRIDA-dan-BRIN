"""Uji statistik non-parametrik + ukuran efek. Data interaksi sangat miring (skewed),
sehingga rata-rata & uji-t tidak tepat; dipakai median, bootstrap, Kruskal-Wallis, Mann-Whitney."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as ss

from . import config as C


def holm(pvals) -> np.ndarray:
    """Koreksi Holm-Bonferroni (mengendalikan family-wise error)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def bootstrap_ci(x, stat=np.median, n_boot: int = 2000, alpha: float = 0.05, seed: int = C.RANDOM_STATE):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = stat(x[idx], axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(x)), float(lo), float(hi)


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    u = ss.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def interpret_delta(d: float) -> str:
    if not np.isfinite(d):
        return "-"
    a = abs(d)
    return "diabaikan" if a < 0.147 else "kecil" if a < 0.33 else "sedang" if a < 0.474 else "besar"


def kruskal(df: pd.DataFrame, value: str, group: str, min_n: int = 5) -> dict:
    """Kruskal-Wallis + epsilon^2. Grup dengan n < min_n dibuang."""
    d = df[[value, group]].dropna()
    groups = [g[value].to_numpy() for _, g in d.groupby(group) if len(g) >= min_n]
    if len(groups) < 2:
        return {"H": np.nan, "p": np.nan, "epsilon2": np.nan, "k": len(groups), "n": len(d)}
    H, p = ss.kruskal(*groups)
    n = sum(len(g) for g in groups)
    k = len(groups)
    eps2 = max(0.0, (H - k + 1) / (n - k)) if n > k else np.nan
    return {"H": float(H), "p": float(p), "epsilon2": float(eps2), "k": k, "n": n}


def pairwise_mannwhitney(df: pd.DataFrame, value: str, group: str, min_n: int = 5) -> pd.DataFrame:
    d = df[[value, group]].dropna()
    cats = [c for c, g in d.groupby(group) if len(g) >= min_n]
    rows = []
    for a, b in combinations(cats, 2):
        x, y = d.loc[d[group] == a, value], d.loc[d[group] == b, value]
        p = ss.mannwhitneyu(x, y, alternative="two-sided").pvalue
        delta = cliffs_delta(x, y)
        rows.append({"Grup A": a, "Grup B": b, "n A": len(x), "n B": len(y),
                     "Median A": x.median(), "Median B": y.median(),
                     "p": p, "Cliff's delta": delta, "Efek": interpret_delta(delta)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p (Holm)"] = holm(out["p"])
        out["Signifikan (a=0.05)"] = out["p (Holm)"] < 0.05
    return out


def format_effect_by_account(d: pd.DataFrame) -> pd.DataFrame:
    """Apakah REI berbeda antar format, di dalam tiap akun, dan di seluruh akun (pooled)?"""
    v = d[d["rei"].notna()]
    rows = []
    for name, part in list(v.groupby("akun")) + [("Semua akun (REI)", v)]:
        r = kruskal(part, "rei", "format")
        rows.append({"Cakupan": name, "n": r["n"], "Jumlah format": r["k"], "H": r["H"],
                     "p": r["p"], "epsilon^2": r["epsilon2"]})
    out = pd.DataFrame(rows)
    out["Kesimpulan"] = np.where(out["p"] < 0.05, "Ada perbedaan", "Tidak ada bukti perbedaan")
    return out


def missingness_tests(d: pd.DataFrame) -> pd.DataFrame:
    """Apakah ketiadaan likes berkaitan dengan format? (chi-square independensi, per akun).
    Bila ya, likes hilang bukan acak (MNAR/MAR) -> analisis hanya pada likes valid berpotensi bias."""
    rows = []
    for name, part in d.groupby("akun"):
        tab = pd.crosstab(part["format"], part["like_tersedia"])
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            rows.append({"Akun": name, "chi2": np.nan, "dof": np.nan, "p": np.nan,
                         "Cramer's V": np.nan, "Catatan": "Tidak ada variasi (semua valid / semua hilang)"})
            continue
        chi2, p, dof, _ = ss.chi2_contingency(tab)
        v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
        rows.append({"Akun": name, "chi2": chi2, "dof": dof, "p": p, "Cramer's V": v,
                     "Catatan": "Hilang tidak acak terhadap format" if p < 0.05 else "Tidak ada bukti keterkaitan"})
    return pd.DataFrame(rows)


def feature_correlations(d: pd.DataFrame, features: list[str], target: str = "rei") -> pd.DataFrame:
    v = d[d[target].notna()]
    rows = []
    for f in features:
        if v[f].nunique() < 2:
            continue
        rho, p = ss.spearmanr(v[f], v[target])
        rows.append({"Fitur": f, "Spearman rho": rho, "p": p, "n": len(v)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p (Holm)"] = holm(out["p"])
        out = out.sort_values("p").reset_index(drop=True)
    return out


def summary_by(d: pd.DataFrame, by: list[str], value: str = "interaksi_tercatat") -> pd.DataFrame:
    rows = []
    for key, part in d.groupby(by):
        med, lo, hi = bootstrap_ci(part[value])
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "n total": len(part), "n valid": int(part[value].notna().sum()),
                     "Median": med, "CI95 bawah": lo, "CI95 atas": hi})
    return pd.DataFrame(rows)
