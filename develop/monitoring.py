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
    python develop/monitoring.py --performance    # hit rate sinyal live vs hasil aktual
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

from shared.config import (ARTIFACT_DIR, LOG_DIR, CLASS_NAMES, CLASS_LONG,
                           CLASS_SHORT, Config, json_safe)
from shared.drift import check_drift, load_reference
from shared.registry import resolve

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


def update_actuals(cfg: Config, path: Path = PRED_LOG, verbose: bool = True) -> pd.DataFrame | None:
    """
    Isi kolom `actual_label` di log prediksi: untuk setiap candle yang dicatat,
    hitung label triple-barrier yang SEBENARNYA terjadi dari data terbaru.
    Candle yang jendela masa depannya (horizon bar) belum lewat dibiarkan kosong.
    Duplikat (candle yang sama dicatat berkali-kali) dirapikan.
    """
    from model_building.data_collection import collect
    from model_building.features import build_features

    if not Path(path).exists():
        return None
    log = pd.read_csv(path)
    if log.empty:
        return log
    log["timestamp"] = pd.to_datetime(log["timestamp"], utc=True)
    log = log.drop_duplicates("timestamp", keep="last").sort_values("timestamp")

    df_raw = collect(cfg, use_cache=False, verbose=verbose)
    feat, _ = build_features(df_raw, cfg, keep_unlabeled=True)
    truth = feat[["timestamp", "label"]].copy()
    truth["timestamp"] = pd.to_datetime(truth["timestamp"], utc=True)
    truth = truth[truth["label"] >= 0].rename(columns={"label": "_actual"})

    log = log.merge(truth, on="timestamp", how="left")
    log["actual_label"] = log["_actual"]
    log = log.drop(columns="_actual")
    log.to_csv(path, index=False)
    return log


def rolling_performance(cfg: Config, window: int = 200, path: Path = PRED_LOG) -> dict:
    """
    Evaluasi live dari log prediksi (setelah update_actuals):
      * hit rate sinyal BUY/SELL: label aktual = arah sinyal (TP kena dulu)
      * akurasi kelas model vs label aktual
    Hit rate dibandingkan dengan win rate impas = SL / (SL + TP); di bawah itu
    sistem rugi bahkan sebelum fee.
    """
    if not Path(path).exists():
        return {"status": "no_log",
                "message": f"{path} belum ada. Catat sinyal dengan: "
                           f"python develop/deployment.py --log"}
    df = pd.read_csv(path)
    if "actual_label" not in df.columns or df["actual_label"].notna().sum() == 0:
        return {"status": "no_labels",
                "message": f"Belum ada candle yang horizon {cfg.horizon} bar-nya lewat.",
                "n_predictions": int(len(df))}

    done = df.dropna(subset=["actual_label"]).tail(window)
    actual = done["actual_label"].astype(int)
    breakeven = cfg.stop_loss_atr / (cfg.stop_loss_atr + cfg.take_profit_atr)
    res: dict = {"status": "ok", "n_evaluated": int(len(done)),
                 "winrate_impas": round(breakeven, 3)}

    if "model_label" in done.columns:
        res["akurasi_model"] = round(float((done["model_label"].astype(int) == actual).mean()), 4)

    if "signal" in done.columns:
        side_class = done["signal"].map({"BUY": CLASS_LONG, "SELL": CLASS_SHORT})
        traded = side_class.notna()
        res["n_sinyal_trading"] = int(traded.sum())
        if traded.any():
            hit = float((side_class[traded].astype(int) == actual[traded]).mean())
            res["hit_rate_sinyal"] = round(hit, 4)
            res["verdict"] = ("sehat — di atas win rate impas" if hit >= breakeven + 0.05 else
                              "waspada — dekat win rate impas" if hit >= breakeven else
                              "buruk — di bawah win rate impas, hentikan & retrain")
            if traded.sum() < 30:
                res["catatan"] = "kurang dari 30 sinyal: belum signifikan secara statistik"
    res["distribusi_aktual"] = {CLASS_NAMES[int(k)]: round(float(v), 4)
                                for k, v in actual.value_counts(normalize=True).items()}
    return res


# ======================================================================
# CLI
# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Monitoring model BTC CNN-BiGRU")
    ap.add_argument("--check", action="store_true", help="cek data drift (PSI)")
    ap.add_argument("--performance", action="store_true",
                    help="isi label aktual di log lalu hitung performa live")
    ap.add_argument("--tail", type=int, default=720, help="jumlah bar terbaru dicek")
    ap.add_argument("--top", type=int, default=10, help="tampilkan n fitur ter-drift")
    ap.add_argument("--source", default=None,
                    choices=["auto", "binance", "yahoo", "bitstamp"])
    ap.add_argument("--model", default=None,
                    help="nama run di models/ (default: models/LATEST)")
    a = ap.parse_args()

    if not (a.check or a.performance):
        a.check = True

    run_dir = resolve(a.model)
    print(f"model: {run_dir.name}")
    cfg = Config.load(run_dir / "config.json")
    if a.source or cfg.source in ("csv", "synthetic"):
        cfg.source = a.source or "auto"

    if a.check:
        from model_building.data_collection import collect
        from model_building.features import build_features

        ref = load_reference(run_dir / "reference_stats.json")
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
        print("\n=== PERFORMA LIVE ===")
        update_actuals(cfg)
        print(json.dumps(json_safe(rolling_performance(cfg)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
