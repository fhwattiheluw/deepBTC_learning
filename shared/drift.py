"""
shared/drift.py — perhitungan data drift yang dipakai oleh DUA folder:

  * model_building/train_model.py  -> build_reference(): menyimpan distribusi
    fitur data training sebagai baseline saat model dibuat.
  * develop/monitoring.py          -> check_drift(): membandingkan data pasar
    terbaru terhadap baseline tersebut.

PSI (Population Stability Index):
    PSI < 0.10   -> distribusi stabil
    0.10 - 0.25  -> perlu diperhatikan (WARN)
    PSI > 0.25   -> drift signifikan (ALERT, pertimbangkan retrain)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from shared.config import ARTIFACT_DIR, CLASS_NAMES, Config, dump_json

N_BINS = 10


# ======================================================================
# Baseline (dibuat sekali saat training)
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
            # proporsi NYATA data train per bin. Fitur diskrit (jam, hari) dan
            # fitur yang di-clip punya massa besar di satu nilai, sehingga bin
            # kuantil TIDAK berbobot sama — asumsi 1/N_BINS memicu alarm palsu.
            "bin_props": [float(x) for x in _bin_props(qs, vals)],
        }

    dump_json(path, ref)
    return ref


def _open_edges(edges) -> np.ndarray:
    e = np.asarray(edges, dtype="float64").copy()
    e[0], e[-1] = -np.inf, np.inf
    return e


def _bin_props(edges, values: np.ndarray) -> np.ndarray:
    values = values[np.isfinite(values)]
    counts = np.histogram(values, bins=_open_edges(edges))[0].astype("float64")
    return counts / max(counts.sum(), 1.0)


def load_reference(path: Path | str = ARTIFACT_DIR / "reference_stats.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ======================================================================
# PSI
# ======================================================================
def psi(reference_edges: list[float], new_values: np.ndarray,
        ref_props: list[float] | np.ndarray | None = None) -> float:
    """
    Population Stability Index antara distribusi referensi (proporsi data train
    per bin) dan distribusi data baru. Bila ref_props tidak ada (artifact lama),
    dipakai asumsi bin berbobot sama.
    """
    edges = np.asarray(reference_edges, dtype="float64")
    if edges.size < 2:
        return 0.0
    new_values = new_values[np.isfinite(new_values)]
    if new_values.size == 0:
        return 0.0

    n_bins = edges.size - 1
    expected = (np.full(n_bins, 1.0 / n_bins) if ref_props is None
                else np.asarray(ref_props, dtype="float64"))
    actual = _bin_props(edges, new_values)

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
        val = psi(stats["bin_edges"], recent[col].to_numpy(dtype="float64"),
                  stats.get("bin_props"))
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
