"""
===============================================================================
 PIPELINE PELATIHAN MODEL — BTC DEEP LEARNING
===============================================================================
 Tahap 1. Pengumpulan Data            -> data_collection.collect()
 Tahap 2. Pra-pemrosesan & Feature    -> features.build_features(), prepare_dataset()
 Tahap 3. Deep Neural Network         -> model_dnn.DNNEnsemble (CNN-BiGRU)
                                         Conv1D -> BiGRU -> Dense(softmax 3)
 Tahap 4. Evaluasi Model              -> walk_forward.run_walk_forward()
                                         (Walk-Forward Validation, bukan acak)
 Tahap 5. Deployment & Monitoring     -> artifacts/ + monitoring.build_reference()

Contoh pemakaian
----------------
    # CNN-BiGRU + walk-forward 5 fold, data real Binance 2 tahun
    python model_building/train_model.py --days 720 --interval 1h

    # skema rolling (jendela train tetap) dan 8 fold
    python model_building/train_model.py --wf-scheme rolling --n-folds 8

    # arsitektur lain / validasi holdout tunggal (cara lama)
    python model_building/train_model.py --arch lstm
    python model_building/train_model.py --validation holdout

    # uji cepat tanpa internet (data sintetis — hanya untuk cek pipeline)
    python model_building/train_model.py --source synthetic --days 400 --epochs 40

    # paksa backend tertentu / arsitektur LSTM
    python model_building/train_model.py --backend keras --arch lstm

Keluaran
--------
    models/<run>/  final/ (model final + scaler), folds/fold_k/ (model tiap
                   fold + scaler + threshold), config.json, metrics.json,
                   manifest.json, reference_stats.json, wf_predictions.csv
    models/LATEST  nama run terbaru, dipakai otomatis oleh simulasi & live
    reports/    training_curve.png, confusion_matrix.png,
                walkforward_folds.png, class_report.txt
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
from shared.config import (REPORT_DIR, CLASS_NAMES, Config,
                           CLASS_LONG, CLASS_SHORT, dump_json)
from shared.drift import build_reference
from shared.registry import new_run_dir, set_latest, write_manifest
from model_building.data_collection import collect
from model_building.features import build_features, prepare_dataset, prepare_fold
from model_building.model_dnn import DNNEnsemble, resolve_backend, needs_sequence
from model_building.walk_forward import (NO_TRADE, full_fold, run_walk_forward,
                                         summarize_folds)

LABELS = [0, 1, 2]
TARGET_NAMES = [CLASS_NAMES[i] for i in LABELS]


# ======================================================================
# TAHAP 4 — EVALUASI MODEL
# ======================================================================
def evaluate(model: DNNEnsemble, X, y, idx, df: pd.DataFrame,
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


def evaluate_predictions(pred_df: pd.DataFrame, split_name: str) -> dict:
    """
    Evaluasi dari DataFrame prediksi (dipakai untuk hasil walk-forward
    gabungan, di mana setiap bar diprediksi oleh model fold-nya sendiri).
    """
    y = pred_df["label"].to_numpy(dtype="int64")
    proba = pred_df[["p_short", "p_flat", "p_long"]].to_numpy(dtype="float64")
    pred = proba.argmax(axis=1)
    fwd = pred_df["fwd_return"].to_numpy(dtype="float64")

    try:
        auc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    except Exception:                                   # noqa: BLE001
        auc = float("nan")

    econ = {}
    for cls, name in CLASS_NAMES.items():
        mask = pred == cls
        econ[name] = {
            "n_prediksi": int(mask.sum()),
            "mean_fwd_return_pct": float(np.mean(fwd[mask]) * 100) if mask.any() else 0.0,
            "hit_rate_arah_pct": float("nan"),
        }
    m_long, m_short = pred == CLASS_LONG, pred == CLASS_SHORT
    edge = ((np.mean(fwd[m_long]) if m_long.any() else 0.0)
            - (np.mean(fwd[m_short]) if m_short.any() else 0.0)) * 100

    return {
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


def plot_folds(fold_info: list[dict], path) -> None:
    """ROI out-of-sample strategi vs Buy & Hold per fold walk-forward."""
    if not fold_info:
        return
    fig, ax = viz.new_figure(10, 4.6)
    x = np.arange(len(fold_info))
    w = 0.38
    strat = [r.get("test_roi_pct", 0.0) for r in fold_info]
    bh = [r.get("buy_hold_pct", 0.0) for r in fold_info]
    labels = [f"fold {r['fold']}\n{r['test_mulai'][:10]}" for r in fold_info]

    b1 = ax.bar(x - w / 2 - 0.01, strat, width=w, color=viz.S1, label="Strategi CNN-BiGRU")
    b2 = ax.bar(x + w / 2 + 0.01, bh, width=w, color=viz.S2, label="Buy & Hold")
    ax.axhline(0, color=viz.NEUTRAL, linewidth=1)
    span = max(max(map(abs, strat + bh)), 1.0)
    for bars, vals in ((b1, strat), (b2, bh)):
        for rect, v in zip(bars, vals):
            off = span * 0.02
            ax.text(rect.get_x() + rect.get_width() / 2, v + (off if v >= 0 else -off),
                    f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=8, color=viz.TEXT)
    for i, r in enumerate(fold_info):
        if not r.get("trading_aktif", True):
            ax.text(i - w / 2, span * 0.06, "tidak\ntrading", ha="center",
                    fontsize=7.5, color=viz.TEXT_2)
    ax.set_xticks(x, labels)
    ax.set_ylim(-span * 1.25, span * 1.25)
    viz.style_axes(ax, "ROI out-of-sample per fold walk-forward", "", "return (%)")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=viz.TEXT_2, loc="lower left")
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
        description="Latih model CNN-BiGRU untuk prediksi arah harga BTC",
        epilog="Parameter yang tidak diisi memakai profil timeframe "
               "(lihat PROFILES di shared/config.py).")
    ap.add_argument("--timeframe", "--interval", dest="interval", default="1h",
                    help="1h | 4H | 1D | 1W | 1M (default 1h)")
    ap.add_argument("--years", type=float, default=8.0,
                    help="jumlah tahun data terakhir (default 8)")
    ap.add_argument("--days", type=int, default=None, help="menimpa --years")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--source", default="auto",
                    choices=["auto", "binance", "yahoo", "bitstamp", "synthetic", "csv"])
    ap.add_argument("--csv-path", default="")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--lookback", type=int, default=None,
                    help="jumlah candle per sampel input (default: profil)")
    ap.add_argument("--horizon", type=int, default=None,
                    help="batas waktu triple-barrier dalam candle (default: profil)")
    ap.add_argument("--label-mode", default=None,
                    choices=["triple_barrier", "fixed_horizon"])
    ap.add_argument("--threshold", type=float, default=None,
                    help="ambang return (hanya label fixed_horizon)")
    ap.add_argument("--ensemble", type=int, default=None,
                    help="jumlah model per ensemble (seed berbeda)")
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="seed acak; jalankan beberapa seed untuk mengukur variasi hasil")
    ap.add_argument("--stop-loss-atr", type=float, default=None)
    ap.add_argument("--take-profit-atr", type=float, default=None)
    ap.add_argument("--backend", default=None, choices=["auto", "keras", "sklearn"])
    ap.add_argument("--arch", default=None, choices=["cnn_bigru", "lstm", "mlp"])
    ap.add_argument("--validation", default=None, choices=["walkforward", "holdout"],
                    help="walkforward = uji berjalan antiwaktu (disarankan)")
    ap.add_argument("--n-folds", type=int, default=None)
    ap.add_argument("--wf-scheme", default=None, choices=["expanding", "rolling"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()

    try:
        cfg = Config.for_timeframe(
            a.interval, symbol=a.symbol, source=a.source, csv_path=a.csv_path,
            history_days=a.days or int(round(a.years * 365.25)),
            lookback=a.lookback, horizon=a.horizon, label_mode=a.label_mode,
            label_threshold=a.threshold, ensemble=a.ensemble, patience=a.patience,
            random_state=a.seed, stop_loss_atr=a.stop_loss_atr,
            take_profit_atr=a.take_profit_atr, backend=a.backend, arch=a.arch,
            validation=a.validation, n_folds=a.n_folds, wf_scheme=a.wf_scheme,
            epochs=a.epochs, batch_size=a.batch_size)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if a.horizon is not None:
        cfg.max_hold_bars = a.horizon          # batas lama posisi = horizon label

    print("=" * 72)
    print(" PIPELINE PELATIHAN MODEL DEEP LEARNING — BTC")
    print("=" * 72)
    print(f"   timeframe: {cfg.interval} ({cfg.timeframe_label}) | data "
          f"{cfg.history_days / 365.25:.1f} tahun terakhir | input {cfg.lookback} candle "
          f"| label {cfg.horizon} candle ke depan")


    # ---------------- TAHAP 1 ----------------
    df_raw = collect(cfg, use_cache=not a.no_cache)
    data_source = df_raw.attrs.get("source", "unknown")

    # ---------------- TAHAP 2 ----------------
    print("\n[2/5] Pra-pemrosesan & Feature Engineering ...")
    df_feat, feature_cols = build_features(df_raw, cfg)
    cfg.feature_cols = feature_cols
    backend = resolve_backend(cfg.backend)
    sequence = needs_sequence(cfg.arch, backend)
    shape_txt = (f"sekuens ({cfg.lookback} candle x {len(feature_cols)} fitur)"
                 if sequence else
                 f"{cfg.lookback * len(feature_cols)} neuron (window diratakan)")
    print(f"   fitur    : {len(feature_cols)} indikator")
    print(f"   input    : {shape_txt}")
    if cfg.label_mode == "triple_barrier":
        print(f"   label    : triple-barrier — TP {cfg.take_profit_atr}xATR sebelum "
              f"SL {cfg.stop_loss_atr}xATR dalam {cfg.horizon} bar")
    else:
        print(f"   label    : return {cfg.horizon} bar ke depan, ambang "
              f"±{cfg.label_threshold*100:.2f}%")
    dist = df_feat["label"].value_counts(normalize=True).reindex([0, 1, 2], fill_value=0)
    print(f"   distribusi: SELL {dist[0]:.1%} | HOLD {dist[1]:.1%} | BUY {dist[2]:.1%}")

    if len(df_feat) < 3000:
        print(f"   [PERINGATAN] hanya {len(df_feat)} candle {cfg.interval} setelah warm-up. "
              f"Deep learning butuh ribuan sampel;\n                hasil dengan data "
              f"sekecil ini sangat tidak stabil dan tidak signifikan secara statistik.")

    oos, fold_info, fold_summary = None, [], {}

    # setiap training disimpan di folder run baru -> model lama tidak tertimpa;
    # models/LATEST baru diperbarui setelah semua berhasil disimpan
    run_dir = new_run_dir(cfg)
    print(f"\n   folder model : {run_dir.relative_to(run_dir.parent.parent)}")

    # ---------------- TAHAP 3 + 4 ----------------
    if cfg.validation == "walkforward":
        print(f"\n[3/5] Deep Neural Network — arsitektur {cfg.arch.upper()} "
              f"(backend={backend})")
        print(f"[4/5] Walk-Forward Validation — {cfg.n_folds} fold, "
              f"skema {cfg.wf_scheme}, purge {cfg.horizon} bar")
        try:
            oos, fold_info = run_walk_forward(df_feat, feature_cols, cfg, verbose=True,
                                              save_dir=run_dir / "folds")
        except ValueError as exc:
            import shutil
            shutil.rmtree(run_dir, ignore_errors=True)   # jangan tinggalkan run kosong
            raise SystemExit(f"\n   [BERHENTI] {exc}")
        fold_summary = summarize_folds(fold_info)

        print(f"\n   --- RINGKASAN ANTAR FOLD ---")
        print(f"   accuracy rata-rata : {fold_summary['accuracy_mean']:.4f} "
              f"± {fold_summary['accuracy_std']:.4f} "
              f"(min {fold_summary['accuracy_min']:.4f}, "
              f"max {fold_summary['accuracy_max']:.4f})")
        print(f"   balanced accuracy  : {fold_summary['balanced_accuracy_mean']:.4f}  "
              f"(baseline acak = 0.3333)")
        print(f"   F1 macro           : {fold_summary['f1_macro_mean']:.4f}")
        print(f"   kestabilan         : "
              f"{'stabil lintas fold' if fold_summary['stabil'] else 'TIDAK stabil — hasil sangat bergantung periode'}")
        print(f"   fold untung        : {fold_summary['fold_profit']} dari "
              f"{fold_summary['n_folds']}  (trading aktif di "
              f"{fold_summary['fold_trading_aktif']} fold)")

        # threshold untuk pemakaian live = median hasil kalibrasi antar fold
        thr_med = fold_summary["threshold_median"]
        if thr_med < NO_TRADE:
            cfg.prob_threshold = thr_med
            print(f"   threshold live     : {thr_med:.2f} (median kalibrasi antar fold)")
        else:
            cfg.prob_threshold = NO_TRADE
            print("   threshold live     : TIDAK TRADING — tidak ada fold yang "
                  "menunjukkan edge di validasi. Jangan pakai model ini untuk live.")

        res_oos = evaluate_predictions(oos, "walk-forward OOS gabungan")
        print_eval(res_oos)

        oos.to_csv(run_dir / "wf_predictions.csv", index=False)
        plot_confusion(res_oos["confusion_matrix"],
                       REPORT_DIR / "confusion_matrix.png",
                       "Confusion matrix — prediksi out-of-sample walk-forward")
        plot_folds(fold_info, REPORT_DIR / "walkforward_folds.png")
        (REPORT_DIR / "class_report.txt").write_text(
            f"WALK-FORWARD OOS\n{res_oos['report']}", encoding="utf-8")

        # model FINAL untuk deployment: dilatih di SELURUH data
        print("\n   Melatih model final (seluruh data) untuk deployment ...")
        ds = prepare_fold(df_feat, feature_cols, cfg,
                          full_fold(len(df_feat), cfg), sequence=sequence)
        seq_shape = ds.X_train.shape[1:] if sequence else None
        model = DNNEnsemble(cfg, ds.input_dim, backend=backend, seq_shape=seq_shape)
        model.fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val, verbose=False)
        res_val = evaluate(model, ds.X_val, ds.y_val, ds.idx_val, ds.df, cfg,
                           "validasi model final")
        print(f"   model final: accuracy validasi {res_val['accuracy']:.4f}")
        res_test = res_oos
        test_start = str(oos["timestamp"].iloc[0])

    else:   # ---------------- holdout tunggal (cara lama) ----------------
        ds = prepare_dataset(df_feat, feature_cols, cfg, flatten=not sequence)
        print(ds.summary())
        print(f"\n[3/5] Melatih DNN {cfg.arch.upper()} (backend={backend}) ...")
        seq_shape = ds.X_train.shape[1:] if sequence else None
        model = DNNEnsemble(cfg, ds.input_dim, backend=backend, seq_shape=seq_shape)
        model.fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val, verbose=True)

        print("\n[4/5] Evaluasi Model ...")
        res_val = evaluate(model, ds.X_val, ds.y_val, ds.idx_val, ds.df, cfg, "validation")
        res_test = evaluate(model, ds.X_test, ds.y_test, ds.idx_test, ds.df, cfg, "test")
        print_eval(res_val)
        print_eval(res_test)
        if res_test.get("n"):
            plot_confusion(res_test["confusion_matrix"],
                           REPORT_DIR / "confusion_matrix.png",
                           "Confusion matrix — data test (out-of-sample)")
            (REPORT_DIR / "class_report.txt").write_text(
                f"VALIDATION\n{res_val.get('report','-')}\n\nTEST\n{res_test['report']}",
                encoding="utf-8")
        test_start = (str(df_feat["timestamp"].iloc[ds.idx_test[0]])
                      if len(ds.idx_test) else None)

    plot_training_curve(model.history, REPORT_DIR / "training_curve.png")

    # ---------------- TAHAP 5 ----------------
    print("\n[5/5] Deployment & Monitoring — menyimpan model ...")
    model.save(run_dir / "final")
    joblib.dump(ds.scaler, run_dir / "final" / "scaler.joblib")
    cfg.save(run_dir / "config.json")

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": data_source,
        "symbol": cfg.symbol, "interval": cfg.interval,
        "period_start": str(df_feat["timestamp"].iloc[0]),
        "period_end": str(df_feat["timestamp"].iloc[-1]),
        "n_features": len(feature_cols), "input_dim": ds.input_dim,
        "backend": backend, "arch": cfg.arch,
        "validation_scheme": cfg.validation,
        "python": platform.python_version(),
        "walkforward_summary": fold_summary,
        "walkforward_folds": fold_info,
        "validation": {k: v for k, v in res_val.items() if k != "report"},
        "test": {k: v for k, v in res_test.items() if k != "report"},
        # dipakai simulasi agar hanya memakai periode out-of-sample
        "test_start_timestamp": test_start,
    }
    dump_json(run_dir / "metrics.json", metrics)
    build_reference(ds, cfg, run_dir / "reference_stats.json")

    manifest = {
        "run_id": run_dir.name,
        "created_utc": metrics["trained_at_utc"],
        "symbol": cfg.symbol, "interval": cfg.interval,
        "source": cfg.source, "data_source_used": data_source,
        # data mentah yang dipakai: fitur butuh histori sejak data_start, dan
        # label model final menyentuh harga sampai data_end -> forward test
        # yang jujur hanya boleh dimulai SETELAH data_end
        "data_start": str(df_raw["timestamp"].iloc[0]),
        "data_end": str(df_raw["timestamp"].iloc[-1]),
        "arch": cfg.arch, "backend": backend, "ensemble": cfg.ensemble,
        "lookback": cfg.lookback, "n_features": len(feature_cols),
        "label": {"mode": cfg.label_mode, "horizon": cfg.horizon,
                  "tp_atr": cfg.take_profit_atr, "sl_atr": cfg.stop_loss_atr},
        "validation_scheme": cfg.validation,
        "walkforward_summary": fold_summary,
        "folds": [{k: r[k] for k in ("fold", "test_mulai", "test_akhir", "threshold",
                                     "test_trades", "test_roi_pct", "test_sharpe",
                                     "test_max_dd_pct", "buy_hold_pct")}
                  for r in fold_info],
        "final": {"threshold_live": cfg.prob_threshold,
                  "trained_until": str(df_feat["timestamp"].iloc[-1])},
        "holdout_test_start": test_start if cfg.validation != "walkforward" else None,
    }
    write_manifest(run_dir, manifest)
    set_latest(run_dir)

    print(f"   model tersimpan -> {run_dir}  ({manifest['size_mb']} MB)")
    if fold_info:
        print(f"                      final/ + {len(fold_info)} model fold di folds/")
    print(f"   models/LATEST   -> {run_dir.name}")
    print(f"   grafik & laporan-> {REPORT_DIR}")
    print("\nSelesai. Simulasi memakai model tersimpan ini:")
    print("   python develop/simulate_trading.py               # model fold, data historis")
    print("   python develop/simulate_trading.py --mode forward  # model final, data baru")
    print("=" * 72)


if __name__ == "__main__":
    main()
