"""Menjalankan seluruh pipeline dari baris perintah (reproducible, dipakai juga oleh CI).

    python scripts/run_pipeline.py            # analisis + evaluasi model + unit test + laporan
    python scripts/run_pipeline.py --skip-tests
Keluaran: reports/evaluation_report.md, reports/test_summary.json, reports/Hasil_Analisis_Instagram.xlsx
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ig_analytics import config as C  # noqa: E402
from ig_analytics import data as D  # noqa: E402
from ig_analytics import evaluation as E  # noqa: E402
from ig_analytics import export  # noqa: E402
from ig_analytics import insights as I  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="path CSV (default: file di data/raw)")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    C.REPORT_DIR.mkdir(exist_ok=True)
    t0 = time.perf_counter()

    raw = D.load_raw(a.csv)
    d = D.clean(raw)
    print(f"[1/4] Data: {len(raw)} baris -> {len(d)} unggahan bersih, {d['akun'].nunique()} akun")
    core = E.compute_core(d, len(raw))
    print(f"[2/4] Statistik + NLP selesai ({core['seconds_core']} dtk); gate lulus: "
          f"{int(core['quality']['gates']['Lulus'].sum())}/{len(core['quality']['gates'])}")
    models = E.compute_models(d)
    print(f"[3/4] Model prediktif selesai ({models['seconds_models']} dtk): {models['verdict']}")

    tests = None
    if not a.skip_tests:
        tests = E.run_unit_tests()
        (C.REPORT_DIR / "test_summary.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
        print(f"[4/4] Unit test: {tests['passed']}/{tests['tests_run']} lulus, {tests['failures']} gagal, "
              f"{tests['errors']} error, {tests['skipped']} dilewati")

    (C.REPORT_DIR / "evaluation_report.md").write_text(E.to_markdown(core, models, tests), encoding="utf-8")
    (C.REPORT_DIR / "Hasil_Analisis_Instagram.xlsx").write_bytes(
        export.build_workbook(d, core, models, I.action_plan(d, models["verdict"])))
    print(f"Selesai dalam {time.perf_counter() - t0:.1f} dtk. Laporan: {C.REPORT_DIR}")
    return 0 if (tests is None or tests["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
