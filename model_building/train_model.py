"""
===============================================================================
 PIPELINE PELATIHAN MODEL — BTC DEEP LEARNING
===============================================================================
 Tahap 1. Pengumpulan Data            -> data_collection.collect()
 Tahap 2. Pra-pemrosesan & Feature    -> features.build_features(), prepare_dataset()
 Tahap 3. Deep Neural Network (DNN)   -> model_dnn.DNNModel
 Tahap 4. Evaluasi Model              -> evaluate() di file ini
 Tahap 5. Deployment & Monitoring     -> artifacts/ + monitoring.build_reference()

Contoh pemakaian
----------------
    # training penuh dengan data real Binance 2 tahun, interval 1 jam
    python model_building/train_model.py --days 720 --interval 1h

    # uji cepat tanpa internet (data sintetis — hanya untuk cek pipeline)
    python model_building/train_model.py --source synthetic --days 400 --epochs 40

    # paksa backend tertentu / arsitektur LSTM
    python model_building/train_model.py --backend keras --arch lstm

Keluaran
--------
    artifacts/  model.keras|model.joblib, scaler.joblib, config.json,
                metrics.json, reference_stats.json
    reports/    training_curve.png, confusion_matrix.png, class_report.txt
===============================================================================
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, roc_auc_score)

from shared import viz
from shared.config import (ARTIFACT_DIR, REPORT_DIR, CLASS_NAMES, Config,
                           CLASS_LONG, CLASS_SHORT)
from shared.drift import build_reference
from model_building.data_collection import collect
from model_building.features import build_features, prepare_dataset
from model_building.model_dnn import DNNModel, resolve_backend

LABELS = [0, 1, 2]
TARGET_NAMES = [CLASS_NAMES[i] for i in LABELS]


# ======================================================================
# TAHAP 4 — EVALUASI MODEL
# ======================================================================
def evaluate(model: DNNModel, X, y, idx, df: pd.DataFrame,
             cfg: Config, split_name: str) -> dict:
    """Metrik klasifikasi + metrik ekonomi (mutu sinyal) untuk satu split."""
    if len(y) == 0:
        return {"split": split_name, "n": 0}

    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)

    try:
        auc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    except Exception:                                   # noqa: BLE001
        auc = float("nan")

    # ---- mutu sinyal secara ekonomi: rata-rata return masa depan per prediksi
    fwd = df["fwd_return"].to_numpy()[idx]
    econ = {}
    for cls, name in CLASS_NAMES.items():
        mask = pred == cls
        econ[name] = {
            "n_prediksi": int(mask.sum()),
            "mean_fwd_return_pct": float(np.mean(fwd[mask]) * 100) if mask.any() else 0.0,
            "hit_rate_arah_pct": float(
                np.mean(fwd[mask] > 0) * 100) if mask.any() and cls == CLASS_LONG
            else (float(np.mean(fwd[mask] < 0) * 100) if mask.any() and cls == CLASS_SHORT
                  else float("nan")),
        }

    # edge = selisih return masa depan antara sinyal LONG dan SHORT
    m_long, m_short = pred == CLASS_LONG, pred == CLASS_SHORT
    edge = ((np.mean(fwd[m_long]) if m_long.any() else 0.0)
            - (np.mean(fwd[m_short]) if m_short.any() else 0.0)) * 100

    res = {
        "split": split_name,
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", labels=LABELS,
                                   zero_division=0)),
        "roc_auc_ovr": auc,
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
        "report": classification_report(y, pred, labels=LABELS,
                                        target_names=TARGET_NAMES,
                                        zero_division=0, digits=3),
        "signal_economics": econ,
        "signal_edge_pct": float(edge),
    }
    return res


def print_eval(res: dict) -> None:
    if res.get("n", 0) == 0:
        print(f"   [{res['split']}] kosong")
        return
    print(f"\n   --- {res['split'].upper()} ({res['n']} sampel) ---")
    print(f"   accuracy           : {res['accuracy']:.4f}")
    print(f"   balanced accuracy  : {res['balanced_accuracy']:.4f}  "
          f"(baseline acak = 0.3333)")
    print(f"   F1 macro           : {res['f1_macro']:.4f}")
    print(f"   ROC-AUC (OvR)      : {res['roc_auc_ovr']:.4f}")
    print(f"   edge sinyal        : {res['signal_edge_pct']:+.4f}%  "
          f"(return {CLASS_NAMES[CLASS_LONG]} - {CLASS_NAMES[CLASS_SHORT]})")
    print(res["report"])
    for name, d in res["signal_economics"].items():
        print(f"   {name:<11} n={d['n_prediksi']:>5}  "
              f"mean fwd return {d['mean_fwd_return_pct']:+.3f}%")


# ----------------------------------------------------------------- plot
def plot_training_curve(history: dict, path) -> None:
    if not history:
        return
    fig, ax = viz.new_figure(10, 4.2)
    plotted = False
    if history.get("loss"):
        ax.plot(history["loss"], color=viz.S1, linewidth=2, label="train loss")
        plotted = True
    if history.get("val_loss"):
        ax.plot(history["val_loss"], color=viz.S2, linewidth=2, label="val loss")
        plotted = True
    if not plotted:
        return
    viz.style_axes(ax, "Kurva pelatihan DNN", "epoch", "loss")
    leg = ax.legend(frameon=False, fontsize=9, labelcolor=viz.TEXT_2)
    leg.set_title(None)
    viz.save(fig, path)


def plot_confusion(cm: list, path, title: str) -> None:
    cm = np.asarray(cm, dtype="float64")
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)   # per baris
    fig, ax = viz.new_figure(6.4, 5.2)
    im = ax.imshow(norm, cmap=viz.SEQ_HUE, vmin=0, vmax=1)        # sequential 1 hue
    ax.set_xticks(range(3), TARGET_NAMES, fontsize=8.5)
    ax.set_yticks(range(3), TARGET_NAMES, fontsize=8.5)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]*100:.0f}%",
                    ha="center", va="center", fontsize=9,
                    color=viz.SURFACE if norm[i, j] > 0.55 else viz.TEXT)
    viz.style_axes(ax, title, "prediksi model", "label sebenarnya")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=viz.TEXT_2, labelsize=8)
    viz.save(fig, path)


# ======================================================================
# MAIN
# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Latih model DNN untuk prediksi arah harga BTC")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--days", type=int, default=720)
    ap.add_argument("--source", default="auto",
                    choices=["auto", "binance", "yahoo", "synthetic", "csv"])
    ap.add_argument("--csv-path", default="")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--lookback", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=0.004)
    ap.add_argument("--backend", default="auto", choices=["auto", "keras", "sklearn"])
    ap.add_argument("--arch", default="mlp", choices=["mlp", "lstm"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    a = ap.parse_args()

    cfg = Config(symbol=a.symbol, interval=a.interval, history_days=a.days,
                 source=a.source, csv_path=a.csv_path, lookback=a.lookback,
                 horizon=a.horizon, label_threshold=a.threshold,
                 backend=a.backend, epochs=a.epochs, batch_size=a.batch_size)

    print("=" * 72)
    print(" PIPELINE PELATIHAN MODEL DEEP LEARNING — BTC")
    print("=" * 72)

    # ---------------- TAHAP 1 ----------------
    df_raw = collect(cfg, use_cache=not a.no_cache)
    data_source = df_raw.attrs.get("source", "unknown")

    # ---------------- TAHAP 2 ----------------
    print("\n[2/5] Pra-pemrosesan & Feature Engineering ...")
    df_feat, feature_cols = build_features(df_raw, cfg)
    cfg.feature_cols = feature_cols
    flatten = a.arch != "lstm"
    ds = prepare_dataset(df_feat, feature_cols, cfg, flatten=flatten)
    print(f"   fitur    : {len(feature_cols)} indikator x lookback {cfg.lookback} "
          f"= {ds.input_dim} input neuron")
    print(f"   label    : return {cfg.horizon} bar ke depan, ambang "
          f"±{cfg.label_threshold*100:.2f}%")
    print(ds.summary())

    if len(ds.y_train) < 500:
        print("   [warn] sampel train sangat sedikit — tambah --days.")

    # ---------------- TAHAP 3 ----------------
    backend = resolve_backend(cfg.backend)
    print(f"\n[3/5] Melatih Deep Neural Network (backend={backend}, arch={a.arch}) ...")
    seq_shape = None if flatten else ds.X_train.shape[1:]
    model = DNNModel(cfg, ds.input_dim, backend=backend, arch=a.arch,
                     seq_shape=seq_shape)
    model.fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val, verbose=True)

    # ---------------- TAHAP 4 ----------------
    print("\n[4/5] Evaluasi Model ...")
    res_val = evaluate(model, ds.X_val, ds.y_val, ds.idx_val, ds.df, cfg, "validation")
    res_test = evaluate(model, ds.X_test, ds.y_test, ds.idx_test, ds.df, cfg, "test")
    print_eval(res_val)
    print_eval(res_test)

    plot_training_curve(model.history, REPORT_DIR / "training_curve.png")
    if res_test.get("n"):
        plot_confusion(res_test["confusion_matrix"],
                       REPORT_DIR / "confusion_matrix.png",
                       "Confusion matrix — data test (out-of-sample)")
        (REPORT_DIR / "class_report.txt").write_text(
            f"VALIDATION\n{res_val.get('report','-')}\n\nTEST\n{res_test['report']}",
            encoding="utf-8")

    # ---------------- TAHAP 5 ----------------
    print("\n[5/5] Deployment & Monitoring — menyimpan artifact ...")
    model.save(ARTIFACT_DIR)
    joblib.dump(ds.scaler, ARTIFACT_DIR / "scaler.joblib")
    cfg.save(ARTIFACT_DIR / "config.json")

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": data_source,
        "symbol": cfg.symbol, "interval": cfg.interval,
        "period_start": str(df_feat["timestamp"].iloc[0]),
        "period_end": str(df_feat["timestamp"].iloc[-1]),
        "n_features": len(feature_cols), "input_dim": ds.input_dim,
        "backend": backend, "arch": a.arch,
        "python": platform.python_version(),
        "validation": {k: v for k, v in res_val.items() if k != "report"},
        "test": {k: v for k, v in res_test.items() if k != "report"},
        # indeks awal test disimpan agar simulasi memakai periode out-of-sample
        "test_start_timestamp": (str(df_feat["timestamp"].iloc[ds.idx_test[0]])
                                 if len(ds.idx_test) else None),
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                               encoding="utf-8")
    build_reference(ds, cfg, ARTIFACT_DIR / "reference_stats.json")

    print(f"   model & scaler  -> {ARTIFACT_DIR}")
    print(f"   grafik & laporan-> {REPORT_DIR}")
    print("\nSelesai. Lanjut ke simulasi trading:")
    print("   python develop/simulate_trading.py --period test")
    print("=" * 72)


if __name__ == "__main__":
    main()
