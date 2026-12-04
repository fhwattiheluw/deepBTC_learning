"""
TAHAP 5b — DEPLOYMENT (SERVING)
===============================
Memuat artifact hasil training (model + scaler + config) dan mengubah data
pasar terbaru menjadi satu sinyal trading siap pakai, lengkap dengan level
stop loss / take profit berbasis ATR.

Hanya candle yang SUDAH TUTUP yang dipakai (candle berjalan dibuang saat
pengumpulan data), dan muncul peringatan bila datanya basi.

Pemakaian:
    python develop/deployment.py                       # sinyal candle terakhir
    python develop/deployment.py --last 5              # 5 sinyal terakhir
    python develop/deployment.py --equity 2500         # ukuran posisi untuk akun Anda
    python develop/deployment.py --json --log          # JSON + catat untuk monitoring
    python develop/deployment.py --source bitstamp     # pilih sumber data live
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

import joblib
import numpy as np
import pandas as pd

from shared.backtest import decide, position_size
from shared.config import CLASS_NAMES, Config, json_safe
from model_building.features import build_features, transform_live
from model_building.model_dnn import DNNEnsemble, arch_label, needs_sequence
from model_building.walk_forward import FRAME_COLS
from shared.registry import final_dir, fold_dirs, read_manifest, resolve
from develop.monitoring import log_prediction


# ======================================================================
def load_bundle(model: str | Path | None = None) -> dict:
    """
    Muat model tersimpan: model final + scaler + konfigurasi + metrik.
    `model` = nama run di models/, path folder, atau None (models/LATEST).
    """
    run_dir = resolve(model)
    cfg = Config.load(run_dir / "config.json")
    fdir = final_dir(run_dir)
    # run hasil compare_models.py tanpa --with-final hanya punya model fold:
    # tetap bisa disimulasikan (walkforward/replay), tetapi tidak untuk live
    has_final = ((fdir / "ensemble_meta.json").exists()
                 or (fdir / "model_meta.json").exists())
    ens = DNNEnsemble.load(fdir, cfg) if has_final else None
    scaler = joblib.load(fdir / "scaler.joblib") if has_final else None
    meta = {}
    mp = run_dir / "metrics.json"
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    return {"cfg": cfg, "model": ens, "scaler": scaler, "metrics": meta,
            "run_dir": run_dir, "manifest": read_manifest(run_dir)}


def predict_folds(bundle: dict, df_raw: pd.DataFrame,
                  verbose: bool = True) -> pd.DataFrame:
    """
    Prediksi ulang periode test setiap fold memakai MODEL FOLD YANG TERSIMPAN.

    Tiap fold memuat model + scaler-nya sendiri dari models/<run>/folds/fold_k/
    dan hanya memprediksi periode test fold itu — periode yang tidak pernah
    dilihat model tersebut saat training. Hasilnya setara prediksi walk-forward
    saat training, tetapi dihasilkan oleh model yang dimuat dari disk.
    """
    cfg: Config = bundle["cfg"]
    folds = fold_dirs(bundle["run_dir"])
    if not folds:
        raise FileNotFoundError(
            f"{bundle['run_dir'].name} tidak punya model fold (training holdout "
            f"atau format lama). Pakai --mode forward atau latih ulang.")
    df_feat, _ = build_features(df_raw, cfg, keep_unlabeled=True)
    ts = pd.to_datetime(df_feat["timestamp"], utc=True)
    frames = []
    for fdir in folds:
        info = json.loads((fdir / "fold.json").read_text(encoding="utf-8"))
        t0, t1 = (pd.Timestamp(x) for x in info["test"])
        rows = ((ts >= t0) & (ts <= t1)).to_numpy()
        if not rows.any():
            print(f"   [warn] {fdir.name}: periode test {t0} -> {t1} tidak ada di data")
            continue
        ens = DNNEnsemble.load(fdir, cfg)
        scaler = joblib.load(fdir / "scaler.joblib")
        X, idx = transform_live(df_feat, cfg.feature_cols, scaler, cfg,
                                flatten=not needs_sequence(ens.arch, ens.backend), rows=rows)
        block = df_feat.iloc[idx][FRAME_COLS].copy().reset_index(drop=True)
        proba = ens.predict_proba(X)
        block["p_short"], block["p_flat"], block["p_long"] = proba[:, 0], proba[:, 1], proba[:, 2]
        block["pred_label"] = proba.argmax(axis=1)
        block["confidence"] = proba.max(axis=1)
        block["threshold"] = info["threshold"]
        block["fold"] = info["fold"]
        frames.append(block)
        if verbose:
            thr = info["threshold"]
            print(f"   {fdir.name}: {len(ens.members)} model dimuat | test "
                  f"{str(t0)[:10]} -> {str(t1)[:10]} ({len(block)} candle) | threshold "
                  f"{thr:.2f}" if thr <= 1 else f"   {fdir.name}: tidak trading (tanpa edge)")
    return pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def verify_against_training(pred: pd.DataFrame, run_dir: Path) -> dict | None:
    """
    Bandingkan prediksi model yang dimuat dari disk dengan prediksi yang dibuat
    saat training (wf_predictions.csv). Selisih ~0 membuktikan model yang
    disimulasikan = model yang dievaluasi saat training.
    """
    ref_path = Path(run_dir) / "wf_predictions.csv"
    if not ref_path.exists():
        return None
    ref = pd.read_csv(ref_path)
    ref["timestamp"] = pd.to_datetime(ref["timestamp"], utc=True)
    m = pred.merge(ref, on="timestamp", suffixes=("", "_train"))
    if m.empty:
        return {"n": 0}
    cols = ["p_short", "p_flat", "p_long"]
    diff = np.abs(m[cols].to_numpy() - m[[c + "_train" for c in cols]].to_numpy())
    return {"n": int(len(m)), "max_abs_diff": float(diff.max()),
            "label_sama_pct": float((m["pred_label"] == m["pred_label_train"]).mean() * 100)}


def require_final(bundle: dict) -> None:
    if bundle["model"] is None:
        raise SystemExit(
            f"Run {bundle['run_dir'].name} tidak punya model final (dibuat oleh "
            f"compare_models.py tanpa --with-final). Pakai --mode walkforward / replay, "
            f"atau latih model lengkap: python model_building/train_model.py "
            f"--arch {bundle['cfg'].arch}")


def predict_frame(bundle: dict, df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Hasilkan probabilitas tiap kelas untuk seluruh bar yang bisa diprediksi.
    Kembalikan DataFrame: timestamp, OHLC, atr, p_short, p_flat, p_long, signal.
    """
    cfg: Config = bundle["cfg"]
    # keep_unlabeled=True: candle terbaru tetap ikut (labelnya belum diketahui)
    df_feat, feature_cols = build_features(df_raw, cfg, keep_unlabeled=True)

    missing = [c for c in cfg.feature_cols if c not in df_feat.columns]
    if missing:
        raise RuntimeError(f"fitur hilang dibanding saat training: {missing}")
    cols = cfg.feature_cols or feature_cols

    mdl = bundle["model"]
    flatten = not needs_sequence(mdl.arch, mdl.backend)
    X, idx = transform_live(df_feat, cols, bundle["scaler"], cfg, flatten=flatten)
    proba = bundle["model"].predict_proba(X)

    out = df_feat.iloc[idx][["timestamp", "open", "high", "low", "close",
                             "volume", "atr", "trend_ema", "label",
                             "fwd_return"]].copy()
    out = out.reset_index(drop=True)
    out["p_short"] = proba[:, 0]
    out["p_flat"] = proba[:, 1]
    out["p_long"] = proba[:, 2]
    out["pred_label"] = proba.argmax(axis=1)
    out["confidence"] = proba.max(axis=1)
    out["threshold"] = cfg.prob_threshold
    return out


def to_signal(row: pd.Series, cfg: Config, equity: float | None = None) -> dict:
    """Ubah satu baris prediksi menjadi instruksi trading + level risiko + ukuran posisi."""
    price = float(row["close"])
    atr = float(row["atr"])
    p_long, p_short = float(row["p_long"]), float(row["p_short"])
    equity = cfg.initial_capital if equity is None else equity

    sig = decide(row, cfg)
    if sig is not None and sig[0] == "BUY":
        side, conf = sig
        sl = price - cfg.stop_loss_atr * atr
        tp = price + cfg.take_profit_atr * atr
    elif sig is not None:
        side, conf = sig
        sl = price + cfg.stop_loss_atr * atr
        tp = price - cfg.take_profit_atr * atr
    else:
        side, conf = "HOLD", float(row["p_flat"])
        sl = tp = float("nan")
    qty = position_size(equity, price, atr, cfg) if side != "HOLD" else 0.0
    trend = ("naik" if price > float(row["trend_ema"]) else "turun") \
        if "trend_ema" in row.index and pd.notna(row["trend_ema"]) else "-"

    return {
        "timestamp": str(row["timestamp"]),
        "price": round(price, 2),
        "signal": side,
        "confidence": round(conf, 4),
        "p_short": round(p_short, 4),
        "p_flat": round(float(row["p_flat"]), 4),
        "p_long": round(p_long, 4),
        "pred_class": CLASS_NAMES[int(row["pred_label"])],
        "atr": round(atr, 2),
        "stop_loss": None if np.isnan(sl) else round(sl, 2),
        "take_profit": None if np.isnan(tp) else round(tp, 2),
        "risk_pct": None if np.isnan(sl) else round(abs(price - sl) / price * 100, 2),
        "qty_btc": round(qty, 6),
        "notional_usdt": round(qty * price, 2),
        "risk_usdt": round(qty * abs(price - sl), 2) if side != "HOLD" else 0.0,
        "tren_50_hari": trend,
        "threshold": round(float(row.get("threshold", cfg.prob_threshold)), 3),
    }


# ======================================================================
def check_freshness(pred: pd.DataFrame, cfg: Config) -> str | None:
    """Peringatan bila candle terakhir terlalu lama (data basi / sumber statis)."""
    step = pd.Timedelta(hours=24 / cfg.bars_per_day)
    last = pd.to_datetime(pred["timestamp"].iloc[-1], utc=True)
    age = pd.Timestamp.now(tz="UTC") - (last + step)     # sejak candle itu tutup
    if age > 2 * step:
        return (f"candle terakhir ({last}) sudah tutup {age} yang lalu — data BASI. "
                f"Sinyal ini bukan sinyal saat ini.")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Hasilkan sinyal trading dari model")
    ap.add_argument("--last", type=int, default=1, help="jumlah candle terakhir")
    ap.add_argument("--json", action="store_true", help="keluaran JSON")
    ap.add_argument("--log", action="store_true", help="catat ke logs/predictions.csv")
    ap.add_argument("--no-cache", action="store_true", help="paksa unduh data baru")
    ap.add_argument("--source", default=None,
                    choices=["auto", "binance", "yahoo", "bitstamp"],
                    help="sumber data live (default: sumber saat training, "
                         "kecuali csv/synthetic -> auto)")
    ap.add_argument("--equity", type=float, default=None,
                    help="ekuitas akun Anda (USDT) untuk menghitung ukuran posisi")
    ap.add_argument("--model", default=None,
                    help="nama run di models/ (default: models/LATEST)")
    a = ap.parse_args()

    from model_building.data_collection import collect

    bundle = load_bundle(a.model)
    if not a.json:
        print(f"   model    : {bundle['run_dir'].name}")
    cfg: Config = bundle["cfg"]
    trained_src = cfg.source
    # training dari CSV/sintetis tidak boleh dipakai sebagai sumber sinyal live
    cfg.source = a.source or (trained_src if trained_src not in ("csv", "synthetic") else "auto")
    if not a.json and cfg.source != trained_src:
        print(f"   sumber data live: {cfg.source} (training memakai {trained_src})")
    df_raw = collect(cfg, use_cache=not a.no_cache, verbose=not a.json)
    require_final(bundle)
    pred = predict_frame(bundle, df_raw)

    stale = check_freshness(pred, cfg)
    n_last = max(1, min(a.last, len(pred)))
    signals = [to_signal(pred.iloc[i], cfg, equity=a.equity) for i in range(-n_last, 0)]
    for s, i in zip(signals, range(-n_last, 0)):
        s["model_label"] = int(pred.iloc[i]["pred_label"])
        if stale:
            s["peringatan"] = stale

    if a.log:
        logged = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
        for s in signals:
            log_prediction({"logged_utc": logged, "timestamp": s["timestamp"],
                            "price": s["price"], "signal": s["signal"],
                            "confidence": s["confidence"], "p_short": s["p_short"],
                            "p_flat": s["p_flat"], "p_long": s["p_long"],
                            "model_label": s["model_label"],
                            "threshold": s["threshold"], "actual_label": None})

    if a.json:
        print(json.dumps(json_safe(signals), indent=2))
        return

    print(f"\n=== SINYAL TRADING (model {arch_label(cfg.arch)}) ===")
    if stale:
        print(f"[PERINGATAN] {stale}")
    if cfg.prob_threshold > 1:
        print("[PERINGATAN] walk-forward tidak menemukan edge di validasi — "
              "model ini dikonfigurasi untuk TIDAK trading.")
    for s in signals:
        mark = {"BUY": "▲", "SELL": "▼", "HOLD": "·"}[s["signal"]]
        print(f"{s['timestamp']}  {mark} {s['signal']:<4} "
              f"harga {s['price']:>12,.2f}  conf {s['confidence']:.3f}  "
              f"(S {s['p_short']:.2f} / F {s['p_flat']:.2f} / L {s['p_long']:.2f})")
        if s["stop_loss"] is not None:
            print(f"{'':20}   stop loss {s['stop_loss']:,.2f} "
                  f"({s['risk_pct']}%)  take profit {s['take_profit']:,.2f}")
            print(f"{'':20}   ukuran posisi {s['qty_btc']} BTC "
                  f"(~{s['notional_usdt']:,.0f} USDT), risiko {s['risk_usdt']:,.2f} USDT"
                  f"  | tren 50 hari: {s['tren_50_hari']}")
    if a.equity is None:
        print(f"\nUkuran posisi dihitung untuk ekuitas {cfg.initial_capital:,.0f} USDT; "
              f"pakai --equity untuk akun Anda.")
    print("Catatan: sinyal ini keluaran model statistik, bukan nasihat keuangan.")


if __name__ == "__main__":
    main()
