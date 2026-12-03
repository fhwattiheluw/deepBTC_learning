"""
TAHAP 5a — MONITORING (folder develop/)
=======================================
Memantau model yang sudah dipakai di produksi. Tiga hal yang diawasi:

  1. DATA DRIFT       — distribusi fitur terkini vs distribusi saat training,
                        diukur dengan PSI (lihat shared/drift.py).
  2. PREDICTION DRIFT — pergeseran proporsi sinyal LONG / FLAT / SHORT.
  3. PERFORMANCE DECAY— akurasi bergulir dari log prediksi vs hasil aktual.

Pemakaian:
    python develop/monitoring.py --check          # data drift vs baseline
    python develop/monitoring.py --performance    # akurasi bergulir
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.config import ARTIFACT_DIR, LOG_DIR, CLASS_NAMES, Config
from shared.drift import check_drift, load_reference

PRED_LOG = LOG_DIR / "predictions.csv"
DRIFT_LOG = LOG_DIR / "drift_history.csv"


# ======================================================================
# Logging prediksi & evaluasi performa berjalan
# ======================================================================
def log_prediction(record: dict, path: Path = PRED_LOG) -> None:
    """Catat satu prediksi ke CSV (append) untuk audit & evaluasi kemudian."""
    pd.DataFrame([record]).to_csv(path, mode="a",
                                  header=not Path(path).exists(), index=False)


def log_drift(report: dict, path: Path = DRIFT_LOG) -> None:
    rec = {k: report[k] for k in
           ("checked_utc", "rows_checked", "psi_max", "psi_mean",
            "n_warn", "n_alert", "overall_status")}
    pd.DataFrame([rec]).to_csv(path, mode="a",
                               header=not Path(path).exists(), index=False)


def rolling_performance(window: int = 200, path: Path = PRED_LOG) -> dict:
    """
    Akurasi bergulir dari log prediksi. Membutuhkan kolom `actual_label`
    yang diisi belakangan (setelah horizon terlewati).
    """
    if not Path(path).exists():
        return {"status": "no_log", "message": f"{path} belum ada."}
    df = pd.read_csv(path)
    if "actual_label" not in df.columns or df["actual_label"].notna().sum() == 0:
        return {"status": "no_labels",
                "message": "Belum ada label aktual untuk dievaluasi.",
                "n_predictions": int(len(df))}

    done = df.dropna(subset=["actual_label"]).tail(window)
    acc = float((done["pred_label"].astype(int) == done["actual_label"].astype(int)).mean())
    dist = done["pred_label"].astype(int).value_counts(normalize=True).to_dict()
    return {
        "status": "ok",
        "n_evaluated": int(len(done)),
        "rolling_accuracy": acc,
        "prediction_distribution": {CLASS_NAMES[int(k)]: round(float(v), 4)
                                    for k, v in dist.items()},
        "verdict": ("sehat" if acc >= 0.40 else
                    "menurun — pertimbangkan retrain" if acc >= 0.33 else
                    "buruk — hentikan pemakaian live, retrain"),
    }


# ======================================================================
# CLI
# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Monitoring model BTC DNN")
    ap.add_argument("--check", action="store_true", help="cek data drift (PSI)")
    ap.add_argument("--performance", action="store_true", help="akurasi bergulir")
    ap.add_argument("--tail", type=int, default=720, help="jumlah bar terbaru dicek")
    ap.add_argument("--top", type=int, default=10, help="tampilkan n fitur ter-drift")
    a = ap.parse_args()

    if not (a.check or a.performance):
        a.check = True

    if a.check:
        from model_building.data_collection import collect
        from model_building.features import build_features

        cfg = Config.load(ARTIFACT_DIR / "config.json")
        ref = load_reference()
        df_raw = collect(cfg, use_cache=False, verbose=True)
        df_feat, _ = build_features(df_raw, cfg)
        rep = check_drift(df_feat, ref, cfg, tail_rows=a.tail)
        log_drift(rep)

        print("\n=== DATA DRIFT (PSI) ===")
        print(f"bar diperiksa : {rep['rows_checked']}")
        print(f"PSI max/mean  : {rep['psi_max']:.4f} / {rep['psi_mean']:.4f}")
        print(f"status        : {rep['overall_status']}  "
              f"(WARN {rep['n_warn']}, ALERT {rep['n_alert']})")
        print(f"rekomendasi   : {rep['recommendation']}\n")
        worst = sorted(rep["per_feature"].items(),
                       key=lambda kv: -(kv[1]["psi"] if np.isfinite(kv[1]["psi"]) else 0))
        print(f"{'fitur':<16}{'PSI':>9}  status")
        for name, d in worst[:a.top]:
            print(f"{name:<16}{d['psi']:>9.4f}  {d['status']}")

    if a.performance:
        print("\n=== PERFORMANCE DECAY ===")
        print(json.dumps(rolling_performance(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
