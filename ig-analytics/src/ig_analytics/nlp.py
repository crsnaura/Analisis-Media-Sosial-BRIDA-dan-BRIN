"""NLP caption: TF-IDF + NMF dengan pemilihan jumlah topik berbasis metrik (bukan k tetap),
perbandingan dengan LDA, dan analisis kata berasosiasi dengan engagement (log-odds)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

from . import config as C

STOPWORDS = sorted(ENGLISH_STOP_WORDS.union(C.STOP_ID).union(C.BRAND_STOP))
MIN_WORDS = 4


def eligible(d: pd.DataFrame) -> pd.DataFrame:
    return d[d["jumlah_kata"] >= MIN_WORDS]


def _tfidf(texts, min_df=3, max_df=0.9):
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=STOPWORDS, min_df=min_df, max_df=max_df,
                          max_features=1500, sublinear_tf=True, token_pattern=r"(?u)\b[a-z][a-z0-9]{2,}\b")
    return vec, vec.fit_transform(texts)


def top_terms(components: np.ndarray, terms: np.ndarray, n: int = 10) -> list[list[str]]:
    return [list(terms[np.argsort(c)[::-1][:n]]) for c in components]


def npmi_coherence(topics: list[list[str]], binary_dt, vocab: dict, n: int = 10) -> np.ndarray:
    """Koherensi NPMI berbasis ko-kemunculan antar-dokumen (makin tinggi makin koheren; rentang -1..1)."""
    n_docs = binary_dt.shape[0]
    df = np.asarray(binary_dt.sum(axis=0)).ravel()
    eps = 1e-12
    scores = []
    for words in topics:
        idx = [vocab[w] for w in words[:n] if w in vocab]
        vals = []
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                co = binary_dt[:, idx[a]].multiply(binary_dt[:, idx[b]]).sum() / n_docs
                pa, pb = df[idx[a]] / n_docs, df[idx[b]] / n_docs
                if co <= 0:
                    vals.append(-1.0)
                else:
                    vals.append(np.log((co + eps) / (pa * pb)) / -np.log(co + eps))
        scores.append(np.mean(vals) if vals else np.nan)
    return np.array(scores)


def diversity(topics: list[list[str]], n: int = 10) -> float:
    words = [w for t in topics for w in t[:n]]
    return len(set(words)) / max(len(words), 1)


def _jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def _match_score(ref: list[list[str]], other: list[list[str]]) -> float:
    return float(np.mean([max(_jaccard(r, o) for o in other) for r in ref]))


def _nmf(X, k, seed):
    return NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=2000)


def stability(X, terms, ref_topics, k, n_runs=6, frac=0.8, seed=C.RANDOM_STATE) -> float:
    """Seberapa stabil topik bila data di-subsample 80% dan seed berganti (rata-rata Jaccard best-match)."""
    rng = np.random.default_rng(seed)
    scores = []
    for r in range(n_runs):
        idx = rng.choice(X.shape[0], size=int(frac * X.shape[0]), replace=False)
        m = NMF(n_components=k, init="random", random_state=seed + r, max_iter=2000).fit(X[idx])
        scores.append(_match_score(ref_topics, top_terms(m.components_, terms)))
    return float(np.mean(scores))


def sweep_k(texts, k_range=range(4, 11), n=10) -> pd.DataFrame:
    vec, X = _tfidf(texts)
    terms = np.array(vec.get_feature_names_out())
    vocab = {t: i for i, t in enumerate(terms)}
    binary = (X > 0).astype(int).tocsc()
    rows = []
    for k in k_range:
        if k >= X.shape[1]:
            break
        m = _nmf(X, k, C.RANDOM_STATE).fit(X)
        tops = top_terms(m.components_, terms, n)
        rows.append({"k": k, "Koherensi NPMI": float(np.nanmean(npmi_coherence(tops, binary, vocab, n))),
                     "Diversitas": diversity(tops, n), "Stabilitas": stability(X, terms, tops, k),
                     "Error rekonstruksi": float(m.reconstruction_err_)})
    out = pd.DataFrame(rows)
    z = lambda s: (s - s.mean()) / (s.std(ddof=0) or 1.0)
    out["Skor gabungan"] = z(out["Koherensi NPMI"]) + z(out["Stabilitas"]) + z(out["Diversitas"])
    return out


def choose_k(sweep: pd.DataFrame) -> int:
    best = sweep["Skor gabungan"].max()
    return int(sweep.loc[sweep["Skor gabungan"] >= best - 1e-9, "k"].min())


def compare_models(texts, k, n=10) -> pd.DataFrame:
    """NMF vs LDA pada k yang sama, dengan metrik yang sama."""
    vec, X = _tfidf(texts)
    terms = np.array(vec.get_feature_names_out())
    vocab = {t: i for i, t in enumerate(terms)}
    binary = (X > 0).astype(int).tocsc()
    nmf = _nmf(X, k, C.RANDOM_STATE).fit(X)
    cv = CountVectorizer(ngram_range=(1, 2), stop_words=STOPWORDS, min_df=3, max_df=0.9, max_features=1500,
                         token_pattern=r"(?u)\b[a-z][a-z0-9]{2,}\b")
    Xc = cv.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=k, random_state=C.RANDOM_STATE, learning_method="batch",
                                    max_iter=60).fit(Xc)
    cterms = np.array(cv.get_feature_names_out())
    cvocab = {t: i for i, t in enumerate(cterms)}
    cbin = (Xc > 0).astype(int).tocsc()
    rows = []
    for name, comps, tm, voc, bn in [("NMF + TF-IDF", nmf.components_, terms, vocab, binary),
                                      ("LDA + Count", lda.components_, cterms, cvocab, cbin)]:
        tops = top_terms(comps, tm, n)
        rows.append({"Model": name, "Koherensi NPMI": float(np.nanmean(npmi_coherence(tops, bn, voc, n))),
                     "Diversitas": diversity(tops, n)})
    return pd.DataFrame(rows)


def auto_label(words: list[str], n: int = 3) -> str:
    return " · ".join(words[:n])


def fit_topics(d: pd.DataFrame, k: int | None = None, k_range=range(4, 11)) -> dict:
    """Pipeline topik lengkap. Mengembalikan assignment per unggahan, tabel topik, sweep, dan perbandingan model."""
    s = eligible(d)
    if len(s) < 20:
        return {"ok": False, "note": "Caption terlalu sedikit untuk pemodelan topik."}
    texts = s["caption_bersih"].tolist()
    sweep = sweep_k(texts, k_range)
    k_used = k or choose_k(sweep)
    vec, X = _tfidf(texts)
    terms = np.array(vec.get_feature_names_out())
    m = _nmf(X, k_used, C.RANDOM_STATE)
    W = m.fit_transform(X)
    tops = top_terms(m.components_, terms, 12)
    binary = (X > 0).astype(int).tocsc()
    coh = npmi_coherence(tops, binary, {t: i for i, t in enumerate(terms)}, 10)
    assign = s[["url_post"]].copy()
    assign["topik_id"] = W.argmax(axis=1) + 1
    assign["skor_topik"] = W.max(axis=1)
    topics = pd.DataFrame({"topik_id": np.arange(1, k_used + 1),
                           "label_otomatis": [auto_label(t) for t in tops],
                           "kata_kunci": [", ".join(t[:10]) for t in tops],
                           "koherensi_npmi": coh})
    sizes = assign["topik_id"].value_counts().rename("jumlah_caption")
    topics = topics.merge(sizes, left_on="topik_id", right_index=True, how="left").fillna({"jumlah_caption": 0})
    return {"ok": True, "k": k_used, "k_auto": choose_k(sweep), "assign": assign, "topics": topics, "sweep": sweep,
            "compare": compare_models(texts, k_used), "n_docs": len(s),
            "note": f"TF-IDF (1-2 gram) + NMF; k={k_used} dipilih otomatis dari skor gabungan koherensi/stabilitas/diversitas."}


def example_captions(d: pd.DataFrame, assign: pd.DataFrame, per_topic: int = 3) -> pd.DataFrame:
    m = d.merge(assign, on="url_post")
    top = m.sort_values("skor_topik", ascending=False).groupby("topik_id").head(per_topic)
    return top[["topik_id", "akun", "skor_topik", "caption_asli"]].sort_values(["topik_id", "skor_topik"],
                                                                                ascending=[True, False])


def log_odds(d: pd.DataFrame, group_col: str = "engagement_tinggi", alpha0: float = 200.0,
             top: int = 15) -> pd.DataFrame:
    """Kata yang lebih khas pada caption engagement tinggi vs rendah.
    Log-odds ratio dengan prior Dirichlet informatif (Monroe, Colaresi & Quinn 2008) + z-score."""
    s = eligible(d[d[group_col].notna()])
    cv = CountVectorizer(stop_words=STOPWORDS, min_df=4, token_pattern=r"(?u)\b[a-z][a-z0-9]{2,}\b")
    X = cv.fit_transform(s["caption_bersih"])
    terms = np.array(cv.get_feature_names_out())
    hi = np.asarray(X[(s[group_col] == 1).to_numpy()].sum(axis=0)).ravel().astype(float)
    lo = np.asarray(X[(s[group_col] == 0).to_numpy()].sum(axis=0)).ravel().astype(float)
    tot = hi + lo
    a = alpha0 * tot / tot.sum()
    n1, n0 = hi.sum(), lo.sum()
    delta = (np.log((hi + a) / (n1 + alpha0 - hi - a)) - np.log((lo + a) / (n0 + alpha0 - lo - a)))
    var = 1.0 / (hi + a) + 1.0 / (lo + a)
    out = pd.DataFrame({"kata": terms, "z": delta / np.sqrt(var), "n_tinggi": hi.astype(int), "n_rendah": lo.astype(int)})
    out["kecenderungan"] = np.where(out["z"] > 0, "Engagement tinggi", "Engagement rendah")
    out = out.reindex(out["z"].abs().sort_values(ascending=False).index)
    return out.head(top).reset_index(drop=True)
