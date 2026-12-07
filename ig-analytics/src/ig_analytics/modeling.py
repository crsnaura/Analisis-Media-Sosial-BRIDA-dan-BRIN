"""Model prediktif 'engagement tinggi' dengan evaluasi yang jujur:
- target relatif per akun (REI) agar tidak sekadar menebak 'akun mana'
- pembanding (baseline) Dummy, validasi silang berulang, hold-out temporal
- uji permutasi (apakah lebih baik dari kebetulan?), permutation importance, studi ablasi."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

NUM_CONTENT = ["jumlah_kata", "jumlah_hashtag", "jumlah_mention", "ada_pertanyaan", "ada_cta", "ada_emoji",
               "durasi_video"]
NUM_TIMING = ["jam", "akhir_pekan"]
NUM_CONTROL = ["umur_hari"]
CAT_CONTENT = ["format"]
CAT_TIMING = ["hari"]
FEATURE_GROUPS = {
    "Konten (format, panjang, hashtag, CTA, ...)": (NUM_CONTENT, CAT_CONTENT),
    "Waktu (jam, hari, akhir pekan)": (NUM_TIMING, CAT_TIMING),
    "Kontrol umur unggahan": (NUM_CONTROL, []),
    "Semua fitur": (NUM_CONTENT + NUM_TIMING + NUM_CONTROL, CAT_CONTENT + CAT_TIMING),
}


def _prep(num, cat):
    t = []
    if num:
        t.append(("num", StandardScaler(), num))
    if cat:
        t.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    return ColumnTransformer(t)


def make_model(name: str, num, cat) -> Pipeline:
    est = {
        "Baseline (Dummy)": DummyClassifier(strategy="prior"),
        "Regresi Logistik": LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=5,
                                                class_weight="balanced", random_state=C.RANDOM_STATE, n_jobs=1),
    }[name]
    return Pipeline([("prep", _prep(num, cat)), ("clf", est)])


def modeling_frame(d: pd.DataFrame, target: str = "engagement_tinggi") -> pd.DataFrame:
    return d[d[target].notna()].sort_values("tanggal").reset_index(drop=True)


def _metrics(y, proba, thr=0.5) -> dict:
    pred = (proba >= thr).astype(int)
    out = {"ROC-AUC": np.nan, "PR-AUC": np.nan}
    if len(np.unique(y)) == 2:
        out["ROC-AUC"] = roc_auc_score(y, proba)
        out["PR-AUC"] = average_precision_score(y, proba)
    out.update({"F1": f1_score(y, pred, zero_division=0), "Balanced acc": balanced_accuracy_score(y, pred),
                "Brier": brier_score_loss(y, proba)})
    return out


def cross_validate(d: pd.DataFrame, num, cat, models=("Baseline (Dummy)", "Regresi Logistik", "Random Forest"),
                   target="engagement_tinggi", n_splits=5, n_repeats=3) -> pd.DataFrame:
    """CV berulang; stratifikasi menurut akun x label supaya tiap fold seimbang."""
    m = modeling_frame(d, target)
    X, y = m[num + cat], m[target].astype(int).to_numpy()
    strat = (m["akun"].astype(str) + "_" + m[target].astype(int).astype(str)).to_numpy()
    rows = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=C.RANDOM_STATE + rep)
        for fold, (tr, te) in enumerate(skf.split(X, strat)):
            for name in models:
                pipe = make_model(name, num, cat).fit(X.iloc[tr], y[tr])
                proba = pipe.predict_proba(X.iloc[te])[:, 1]
                rows.append({"Model": name, "repeat": rep, "fold": fold, **_metrics(y[te], proba)})
    return pd.DataFrame(rows)


def summarize_cv(cv: pd.DataFrame) -> pd.DataFrame:
    metrics = ["ROC-AUC", "PR-AUC", "F1", "Balanced acc", "Brier"]
    g = cv.groupby("Model")[metrics]
    mean, sd = g.mean(), g.std()
    n = cv.groupby("Model").size()
    out = mean.copy()
    for mt in metrics:
        out[mt + " (±sd)"] = sd[mt]
    out["ROC-AUC CI95 bawah"] = mean["ROC-AUC"] - 1.96 * sd["ROC-AUC"] / np.sqrt(n)
    out["ROC-AUC CI95 atas"] = mean["ROC-AUC"] + 1.96 * sd["ROC-AUC"] / np.sqrt(n)
    return out.reset_index()


def temporal_holdout(d: pd.DataFrame, num, cat, target="engagement_tinggi", test_frac=0.25,
                     models=("Baseline (Dummy)", "Regresi Logistik", "Random Forest")) -> pd.DataFrame:
    """Latih pada unggahan lebih lama, uji pada yang lebih baru (per akun) -> meniru penggunaan nyata."""
    m = modeling_frame(d, target)
    is_test = pd.Series(False, index=m.index)
    for _, part in m.groupby("akun"):
        cut = int(len(part) * (1 - test_frac))
        is_test.loc[part.index[cut:]] = True
    Xtr, ytr = m.loc[~is_test, num + cat], m.loc[~is_test, target].astype(int)
    Xte, yte = m.loc[is_test, num + cat], m.loc[is_test, target].astype(int)
    rows = []
    for name in models:
        p = make_model(name, num, cat).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        rows.append({"Model": name, "n latih": len(Xtr), "n uji": len(Xte), **_metrics(yte.to_numpy(), p)})
    return pd.DataFrame(rows)


def permutation_significance(d: pd.DataFrame, num, cat, target="engagement_tinggi", n_perm=100) -> dict:
    """H0: fitur tidak membawa informasi tentang label. p kecil -> model lebih baik dari kebetulan."""
    m = modeling_frame(d, target)
    X, y = m[num + cat], m[target].astype(int).to_numpy()
    strat = (m["akun"].astype(str) + "_" + m[target].astype(int).astype(str)).to_numpy()
    cv = list(StratifiedKFold(5, shuffle=True, random_state=C.RANDOM_STATE).split(X, strat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score, perm, p = permutation_test_score(make_model("Regresi Logistik", num, cat), X, y, scoring="roc_auc",
                                                cv=cv, n_permutations=n_perm, random_state=C.RANDOM_STATE, n_jobs=1)
    return {"ROC-AUC": float(score), "ROC-AUC acak (rata-rata)": float(perm.mean()), "p-value": float(p),
            "n_permutasi": n_perm}


def feature_importance(d: pd.DataFrame, num, cat, model="Random Forest", target="engagement_tinggi",
                       n_splits=5, n_repeats=5) -> pd.DataFrame:
    """Permutation importance pada data uji tiap fold (penurunan ROC-AUC bila fitur diacak)."""
    m = modeling_frame(d, target)
    cols = num + cat
    X, y = m[cols], m[target].astype(int).to_numpy()
    strat = (m["akun"].astype(str) + "_" + m[target].astype(int).astype(str)).to_numpy()
    imps = []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=C.RANDOM_STATE).split(X, strat):
        pipe = make_model(model, num, cat).fit(X.iloc[tr], y[tr])
        r = permutation_importance(pipe, X.iloc[te], y[te], scoring="roc_auc", n_repeats=n_repeats,
                                   random_state=C.RANDOM_STATE)
        imps.append(r.importances_mean)
    arr = np.array(imps)
    out = pd.DataFrame({"Fitur": cols, "Penurunan ROC-AUC": arr.mean(0), "SD antar fold": arr.std(0)})
    return out.sort_values("Penurunan ROC-AUC", ascending=False).reset_index(drop=True)


def ablation(d: pd.DataFrame) -> pd.DataFrame:
    """Studi ablasi: (1) label naif vs label REI hanya dengan fitur identitas akun,
    (2) kelompok fitur terpisah dengan Regresi Logistik."""
    m = d[d["interaksi_tercatat"].notna()].copy()
    rows = []
    # (1) label naif: interaksi mentah > median global -> hampir seluruhnya ditentukan 'akun mana'
    naive = (m["interaksi_tercatat"] > m["interaksi_tercatat"].median()).astype(int)
    acc = pd.get_dummies(m["akun"]).astype(float)
    for lab_name, y in [("Label naif (interaksi mentah > median global)", naive),
                        ("Label REI (di atas median akunnya sendiri)", m["engagement_tinggi"].astype(int))]:
        aucs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=C.RANDOM_STATE).split(acc, y):
            clf = LogisticRegression(max_iter=1000).fit(acc.iloc[tr], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[te], clf.predict_proba(acc.iloc[te])[:, 1]))
        rows.append({"Skenario": lab_name, "Fitur": "hanya identitas akun", "ROC-AUC": float(np.mean(aucs)),
                     "Arti": "tinggi = label hanya mencerminkan ukuran akun" if np.mean(aucs) > 0.65
                     else "~0.5 = label bebas dari efek ukuran akun"})
    # (2) kelompok fitur
    for gname, (num, cat) in FEATURE_GROUPS.items():
        cv = cross_validate(d, num, cat, models=("Regresi Logistik",), n_repeats=2)
        rows.append({"Skenario": f"Label REI | fitur: {gname}", "Fitur": ", ".join(num + cat),
                     "ROC-AUC": float(cv["ROC-AUC"].mean()), "Arti": ""})
    return pd.DataFrame(rows)


def verdict(cv_summary: pd.DataFrame, perm: dict) -> str:
    """Kalimat kesimpulan otomatis yang konservatif."""
    best = cv_summary[cv_summary["Model"] != "Baseline (Dummy)"].sort_values("ROC-AUC", ascending=False).iloc[0]
    lo = best["ROC-AUC CI95 bawah"]
    if perm["p-value"] < 0.05 and lo > 0.5:
        a = best["ROC-AUC"]
        strength = "lemah" if a < 0.6 else "lemah-sedang" if a < 0.7 else "sedang" if a < 0.8 else "kuat"
        return (f"Model terbaik ({best['Model']}) memiliki ROC-AUC {best['ROC-AUC']:.2f} "
                f"(CI95 {lo:.2f}–{best['ROC-AUC CI95 atas']:.2f}), signifikan lebih baik dari kebetulan "
                f"(p={perm['p-value']:.3f}). Kekuatan prediksi {strength}; ini asosiasi, bukan sebab-akibat.")
    return (f"Model terbaik ({best['Model']}) hanya mencapai ROC-AUC {best['ROC-AUC']:.2f}; belum cukup bukti "
            f"bahwa fitur konten/waktu memprediksi engagement lebih baik dari kebetulan (p={perm['p-value']:.3f}).")
