"""Orkestrasi analisis + evaluasi sistem (kualitas data, model NLP, model prediktif, kualitas perangkat lunak)."""
from __future__ import annotations

import io
import json
import time
import unittest
import warnings
from pathlib import Path

import pandas as pd

from . import config as C
from . import insights as I
from . import modeling as M
from . import nlp
from . import stats as S
from .data import quality_report

TEST_SUMMARY = C.REPORT_DIR / "test_summary.json"


def compute_core(d: pd.DataFrame, n_raw: int | None = None) -> dict:
    """Bagian cepat (< ~5 dtk): kualitas data, statistik, topik, temuan, prioritas."""
    t0 = time.perf_counter()
    core = {
        "quality": quality_report(d, n_raw),
        "account_summary": I.account_summary(d),
        "format_mix": I.format_mix(d),
        "summary_format": S.summary_by(d, ["akun", "format"]),
        "format_effect": S.format_effect_by_account(d),
        "missingness": S.missingness_tests(d),
        "pairwise": {a: S.pairwise_mannwhitney(p, "rei", "format") for a, p in d.groupby("akun")},
        "correlations": S.feature_correlations(
            d, M.NUM_CONTENT + M.NUM_TIMING + M.NUM_CONTROL),
        "findings": I.findings(d),
        "priority": I.priority_issues(d),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        core["topics"] = nlp.fit_topics(d)
        core["log_odds"] = nlp.log_odds(d)
    core["seconds_core"] = round(time.perf_counter() - t0, 2)
    return core


def compute_models(d: pd.DataFrame, n_perm: int = 100) -> dict:
    """Bagian lambat (~15–25 dtk): evaluasi model prediktif."""
    t0 = time.perf_counter()
    num = M.NUM_CONTENT + M.NUM_TIMING + M.NUM_CONTROL
    cat = M.CAT_CONTENT + M.CAT_TIMING
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = M.cross_validate(d, num, cat)
        summ = M.summarize_cv(cv)
        perm = M.permutation_significance(d, num, cat, n_perm=n_perm)
        out = {"cv": cv, "cv_summary": summ, "holdout": M.temporal_holdout(d, num, cat), "perm": perm,
               "importance": M.feature_importance(d, num, cat), "ablation": M.ablation(d),
               "verdict": M.verdict(summ, perm), "n_model": int(M.modeling_frame(d).shape[0])}
    out["seconds_models"] = round(time.perf_counter() - t0, 2)
    return out


def run_unit_tests(start_dir: str | Path | None = None) -> dict:
    """Jalankan unit test dan kembalikan ringkasan (dipakai script + ditampilkan di aplikasi)."""
    start = str(start_dir or C.ROOT / "tests")
    suite = unittest.defaultTestLoader.discover(start, top_level_dir=str(C.ROOT))
    t0 = time.perf_counter()
    res = unittest.TextTestRunner(verbosity=0, stream=io.StringIO()).run(suite)
    skipped = len(res.skipped)
    return {"tests_run": res.testsRun, "failures": len(res.failures), "errors": len(res.errors), "skipped": skipped,
            "passed": res.testsRun - len(res.failures) - len(res.errors) - skipped,
            "seconds": round(time.perf_counter() - t0, 2), "ok": res.wasSuccessful()}


def load_test_summary() -> dict | None:
    if TEST_SUMMARY.exists():
        return json.loads(TEST_SUMMARY.read_text(encoding="utf-8"))
    return None


def to_markdown(core: dict, models: dict, tests: dict | None) -> str:
    q = core["quality"]
    t = core["topics"]
    L = ["# Laporan Evaluasi Sistem (otomatis)\n", "## 1. Quality gate data\n", q["gates"].to_markdown(index=False), ""]
    if t.get("ok"):
        L += ["## 2. Evaluasi model topik\n", f"k terpilih: **{t['k']}** ({t['note']})\n",
              t["sweep"].round(3).to_markdown(index=False), "", t["compare"].round(3).to_markdown(index=False), ""]
    L += ["## 3. Evaluasi model prediktif\n", models["cv_summary"][["Model", "ROC-AUC", "PR-AUC", "F1", "Balanced acc",
          "ROC-AUC CI95 bawah", "ROC-AUC CI95 atas"]].round(3).to_markdown(index=False), "",
          "Hold-out temporal:\n", models["holdout"].round(3).to_markdown(index=False), "",
          f"Uji permutasi: {models['perm']}\n", f"**Kesimpulan:** {models['verdict']}\n",
          "Studi ablasi:\n", models["ablation"].round(3).to_markdown(index=False), ""]
    if tests:
        L += ["## 4. Pengujian perangkat lunak\n", f"Tes dijalankan: {tests['tests_run']}, lulus: {tests['passed']}, "
              f"gagal: {tests['failures']}, error: {tests['errors']}, dilewati: {tests['skipped']} "
              f"({tests['seconds']} dtk)\n"]
    return "\n".join(L)
