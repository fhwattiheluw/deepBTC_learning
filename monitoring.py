"""
TAHAP 5a — MONITORING
=====================
Tiga hal yang dipantau setelah model dipakai (production monitoring):

  1. DATA DRIFT   — distribusi fitur hari ini vs distribusi saat training,
                    diukur dengan PSI (Population Stability Index) per fitur.
                        PSI < 0.10  -> stabil
                        0.10-0.25   -> perlu diperhatikan (WARN)
                        > 0.25      -> drift signifikan (ALERT, pertimbangkan retrain)
  2. PREDICTION DRIFT — pergeseran proporsi sinyal LONG/FLAT/SHORT.
  3. PERFORMANCE DECAY — akurasi bergulir dari log prediksi vs hasil aktual.

Pemakaian:
    python monitoring.py --check           # bandingkan data terbaru vs referensi
    python monitoring.py --performance     # akurasi bergulir dari logs/predictions.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import ARTIFACT_DIR, LOG_DIR, CLASS_NAMES, Config

PRED_LOG = LOG_DIR / "predictions.csv"
DRIFT_LOG = LOG_DIR / "drift_history.csv"
N_BINS = 10


# ======================================================================
# Referensi (dibuat sekali saat training)
# ======================================================================
def build_reference(ds, cfg: Config, path: Path | str) -> dict:
    """Simpan statistik distribusi fitur data TRAIN sebagai baseline drift."""
    df = ds.df
    train_rows = ds.idx_train
    ref: dict = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "n_train_rows": int(len(train_rows)),
                 "features": {},
                 "label_distribution": {
                     CLASS_NAMES[c]: float(np.mean(ds.y_train == c))
                     for c in (0, 1, 2)}}

    for col in ds.feature_cols:
        vals = df[col].to_numpy()[train_rows]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        qs = np.unique(np.quantile(vals, np.linspace(0, 1, N_BINS + 1)))
        ref["features"][col] = {
            "mean": float(vals.mean()), "std": float(vals.std()),
            "p01": float(np.quantile(vals, 0.01)),
            "p99": float(np.quantile(vals, 0.99)),
            "bin_edges": [float(x) for x in qs],
        }

    Path(path).write_text(json.dumps(ref, indent=2), encoding="utf-8")
    return ref


def load_reference(path: Path | str = ARTIFACT_DIR / "reference_stats.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ======================================================================
# PSI
# ======================================================================
def psi(reference_edges: list[float], new_values: np.ndarray,
        ref_counts: np.ndarray | None = None) -> float:
    """
    Population Stability Index antara distribusi referensi (bin dari kuantil
    train, jadi tiap bin ~ berbobot sama) dan distribusi data baru.
    """
    edges = np.asarray(reference_edges, dtype="float64")
    if edges.size < 3:
        return 0.0
    inner = edges.copy()
    inner[0], inner[-1] = -np.inf, np.inf
    new_values = new_values[np.isfinite(new_values)]
    if new_values.size == 0:
        return 0.0

    n_bins = inner.size - 1
    new_counts = np.histogram(new_values, bins=inner)[0].astype("float64")
    expected = (np.full(n_bins, 1.0 / n_bins) if ref_counts is None
                else ref_counts / ref_counts.sum())
    actual = new_counts / new_counts.sum()

    eps = 1e-6
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def check_drift(df_feat: pd.DataFrame, reference: dict, cfg: Config,
                tail_rows: int | None = None) -> dict:
    """Hitung PSI tiap fitur pada data terbaru; kembalikan ringkasan + status."""
    recent = df_feat.tail(tail_rows) if tail_rows else df_feat
    per_feature = {}
    for col, stats in reference["features"].items():
        if col not in recent.columns:
            per_feature[col] = {"psi": float("nan"), "status": "MISSING"}
            continue
        val = psi(stats["bin_edges"], recent[col].to_numpy(dtype="float64"))
        status = ("OK" if val < cfg.drift_psi_warn
                  else "WARN" if val < cfg.drift_psi_alert else "ALERT")
        per_feature[col] = {"psi": round(val, 4), "status": status,
                            "mean_now": float(np.nanmean(recent[col].to_numpy())),
                            "mean_train": stats["mean"]}

    vals = [v["psi"] for v in per_feature.values() if np.isfinite(v["psi"])]
    n_alert = sum(1 for v in per_feature.values() if v["status"] == "ALERT")
    n_warn = sum(1 for v in per_feature.values() if v["status"] == "WARN")
    overall = "ALERT" if n_alert else "WARN" if n_warn >= 3 else "OK"

    return {
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_checked": int(len(recent)),
        "psi_max": float(max(vals)) if vals else 0.0,
        "psi_mean": float(np.mean(vals)) if vals else 0.0,
        "n_warn": n_warn, "n_alert": n_alert,
        "overall_status": overall,
        "recommendation": {
            "OK": "Model layak dipakai. Lanjut monitoring rutin.",
            "WARN": "Pantau lebih ketat; siapkan jadwal retrain.",
            "ALERT": "Distribusi pasar bergeser signifikan — RETRAIN model.",
        }[overall],
        "per_feature": per_feature,
    }


# ======================================================================
# Logging prediksi & evaluasi performa berjalan
# ======================================================================
def log_prediction(record: dict, path: Path = PRED_LOG) -> None:
    """Catat satu prediksi ke CSV (append) untuk audit & evaluasi kemudian."""
    row = pd.DataFrame([record])
    header = not Path(path).exists()
    row.to_csv(path, mode="a", header=header, index=False)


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
        from data_collection import collect
        from features import build_features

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
