"""
TAHAP 4 — WALK-FORWARD VALIDATION
=================================
Pengujian model deret waktu TIDAK boleh memakai pembagian acak (train_test_split
dengan shuffle) karena akan menimbulkan kebocoran data masa depan (data leakage):
model ikut melihat candle yang secara waktu berada SETELAH data uji.

Walk-forward validation menguji model persis seperti pemakaian nyata:

    fold 1:  [=== train ===][val][purge][ test ]
    fold 2:  [===== train =====][val][purge][ test ]
    fold 3:  [======= train =======][val][purge][ test ]
    ...
                                   waktu  ------>

  * skema "expanding" (anchored): blok train tumbuh, selalu mulai dari data
    paling awal — meniru trader yang terus menambah histori.
  * skema "rolling" (sliding): panjang blok train tetap, jendela bergeser —
    meniru model yang hanya mempercayai rezim pasar terbaru.
  * purge gap sebesar `horizon` dipasang di antara blok agar label sebuah
    sampel train tidak pernah dihitung dari candle yang masuk blok uji.
  * scaler DAN bobot model dilatih ulang dari nol di setiap fold, hanya dengan
    data sebelum blok uji fold tersebut.

Hasil akhirnya adalah satu deret prediksi out-of-sample yang menyambung di
sepanjang waktu — inilah yang dipakai oleh simulasi trading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from shared.config import Config, dump_json
from model_building.features import prepare_fold
from model_building.model_dnn import DNNEnsemble, needs_sequence, resolve_backend
from shared.backtest import backtest


# ======================================================================
@dataclass
class Fold:
    k: int
    train_start: int
    train_end: int        # eksklusif
    val_start: int
    val_end: int          # eksklusif
    test_start: int
    test_end: int         # eksklusif

    def describe(self, df: pd.DataFrame | None = None) -> str:
        if df is not None:
            ts = df["timestamp"]
            return (f"fold {self.k}: train {ts.iloc[self.train_start].date()}"
                    f"->{ts.iloc[self.train_end-1].date()} "
                    f"({self.train_end-self.train_start} bar) | "
                    f"val {self.val_end-self.val_start} bar | "
                    f"test {ts.iloc[self.test_start].date()}"
                    f"->{ts.iloc[self.test_end-1].date()} "
                    f"({self.test_end-self.test_start} bar)")
        return (f"fold {self.k}: train[{self.train_start}:{self.train_end}] "
                f"val[{self.val_start}:{self.val_end}] "
                f"test[{self.test_start}:{self.test_end}]")


def make_folds(n_rows: int, cfg: Config) -> list[Fold]:
    """Bangun daftar fold walk-forward di atas indeks baris df_feat."""
    purge = max(cfg.horizon, 1)
    initial = int(n_rows * cfg.train_ratio)          # blok in-sample fold pertama
    remaining = n_rows - initial
    need = cfg.n_folds * (cfg.lookback + purge + 10)
    if remaining < need:
        min_rows = int(need / (1 - cfg.train_ratio)) + 1
        raise ValueError(
            f"Data terlalu sedikit untuk walk-forward {cfg.n_folds} fold: hanya "
            f"{n_rows} candle {cfg.interval} yang bisa dipakai (butuh >= {min_rows}). "
            f"Pilihan: tambah --years (data Bitstamp tersedia sejak 2012), kurangi "
            f"--n-folds, atau pakai timeframe yang lebih kecil.")

    test_size = remaining // cfg.n_folds
    folds: list[Fold] = []

    for k in range(cfg.n_folds):
        test_start = initial + k * test_size
        test_end = n_rows if k == cfg.n_folds - 1 else test_start + test_size

        in_sample_end = test_start - purge
        in_sample_start = 0 if cfg.wf_scheme == "expanding" \
            else max(0, in_sample_end - initial)

        span = in_sample_end - in_sample_start
        val_len = max(int(span * cfg.wf_val_ratio), cfg.lookback + purge + 1)
        val_start = in_sample_end - val_len
        train_end = val_start - purge

        if train_end - in_sample_start < cfg.lookback + 50:
            raise ValueError(
                f"Blok train fold {k+1} terlalu pendek ({train_end - in_sample_start} "
                f"candle {cfg.interval}). Tambah --years atau pakai timeframe lebih kecil.")

        folds.append(Fold(k=k + 1, train_start=in_sample_start, train_end=train_end,
                          val_start=val_start, val_end=in_sample_end,
                          test_start=test_start, test_end=test_end))
    return folds


def full_fold(n_rows: int, cfg: Config) -> Fold:
    """
    Fold khusus untuk MODEL FINAL yang di-deploy: memakai SELURUH data
    (train + val di ujung), tanpa blok test — karena seluruh pengujian
    out-of-sample sudah dilakukan oleh walk-forward di atas.
    """
    purge = max(cfg.horizon, 1)
    val_len = max(int(n_rows * cfg.val_ratio), cfg.lookback + purge + 1)
    val_start = n_rows - val_len
    return Fold(k=0, train_start=0, train_end=val_start - purge,
                val_start=val_start, val_end=n_rows,
                test_start=n_rows, test_end=n_rows)


# ======================================================================
NO_TRADE = 1.01          # threshold di atas probabilitas maksimum -> tidak trading
FRAME_COLS = ["timestamp", "open", "high", "low", "close", "volume",
              "atr", "trend_ema", "label", "fwd_return"]


def _frame(df_feat: pd.DataFrame, idx: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    block = df_feat.iloc[idx][FRAME_COLS].copy().reset_index(drop=True)
    block["p_short"], block["p_flat"], block["p_long"] = proba[:, 0], proba[:, 1], proba[:, 2]
    block["pred_label"] = proba.argmax(axis=1)
    block["confidence"] = proba.max(axis=1)
    return block


def calibrate_threshold(val_frame: pd.DataFrame, cfg: Config) -> tuple[float, list[dict]]:
    """
    Pilih threshold probabilitas di BLOK VALIDASI (tidak pernah melihat test).

    Kriteria: SQN tertinggi (System Quality Number = sqrt(N) x rata-rata R /
    simpangan R) di antara threshold yang menghasilkan >= min_val_trades
    transaksi. SQN menghargai edge yang konsisten, bukan satu-dua transaksi
    beruntung. Bila tidak ada threshold dengan SQN > 0, fold dianggap tidak
    punya edge dan agen TIDAK trading di blok test-nya (skip_no_edge).
    """
    table, best = [], None
    for thr in cfg.threshold_grid:
        st = backtest(val_frame, cfg, threshold_override=float(thr))
        n, sqn = st.get("total_posisi", 0), st.get("sqn", 0.0)
        table.append({"threshold": float(thr), "trades": n, "sqn": sqn,
                      "roi_pct": st["roi_pct"], "max_dd_pct": st["max_drawdown_pct"]})
        if n >= cfg.min_val_trades and (best is None or sqn > best["sqn"]):
            best = table[-1]
    if best is None or best["sqn"] <= 0:
        return (NO_TRADE if cfg.skip_no_edge else cfg.prob_threshold), table
    return best["threshold"], table


def _ts(df_feat: pd.DataFrame, i: int) -> str:
    return str(df_feat["timestamp"].iloc[i])


def save_fold(fold_dir: Path, model, scaler, fold: "Fold", df_feat: pd.DataFrame,
              threshold: float, rec: dict) -> None:
    """Simpan model + scaler + batas waktu fold agar simulasi bisa memuatnya lagi."""
    fold_dir = Path(fold_dir)
    model.save(fold_dir)
    joblib.dump(scaler, fold_dir / "scaler.joblib")
    dump_json(fold_dir / "fold.json", {
        "fold": fold.k,
        "train": [_ts(df_feat, fold.train_start), _ts(df_feat, fold.train_end - 1)],
        "val": [_ts(df_feat, fold.val_start), _ts(df_feat, fold.val_end - 1)],
        "test": [_ts(df_feat, fold.test_start), _ts(df_feat, fold.test_end - 1)],
        "threshold": threshold,
        "metrics": {k: v for k, v in rec.items() if k != "kalibrasi"},
    })


def run_walk_forward(df_feat: pd.DataFrame, feature_cols: list[str], cfg: Config,
                     verbose: bool = True,
                     save_dir: Path | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """
    Latih ulang model di setiap fold dan kumpulkan prediksi out-of-sample.

    Per fold:
      1. scaler + ensemble K model dilatih hanya dengan blok train fold itu
      2. threshold dikalibrasi di blok validasi (backtest dengan aturan yang
         sama persis dengan simulasi)
      3. blok test diprediksi; threshold fold ikut disimpan per baris

    Bila save_dir diberikan, model + scaler + threshold setiap fold disimpan
    ke save_dir/fold_k/ sehingga simulasi bisa memakai ulang model yang sama.

    Return:
        oos  : DataFrame prediksi OOS tersambung (+ kolom threshold & fold)
        info : ringkasan tiap fold (akurasi, threshold, hasil trading)
    """
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    folds = make_folds(len(df_feat), cfg)
    backend = resolve_backend(cfg.backend)
    sequence = needs_sequence(cfg.arch, backend)
    frames, info = [], []

    for fold in folds:
        if verbose:
            print(f"\n   {fold.describe(df_feat)}")

        ds = prepare_fold(df_feat, feature_cols, cfg, fold, sequence=sequence)
        if len(ds.y_test) == 0:
            continue

        seq_shape = ds.X_train.shape[1:] if ds.X_train.ndim == 3 else None
        model = DNNEnsemble(cfg, ds.input_dim, backend=backend, seq_shape=seq_shape)
        model.fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val, verbose=False)

        # --- kalibrasi threshold di validasi
        val_frame = _frame(df_feat, ds.idx_val, model.predict_proba(ds.X_val))
        if cfg.calibrate_threshold:
            thr, cal_table = calibrate_threshold(val_frame, cfg)
        else:
            thr, cal_table = cfg.prob_threshold, []

        # --- prediksi blok test
        proba = model.predict_proba(ds.X_test)
        pred = proba.argmax(axis=1)
        block = _frame(df_feat, ds.idx_test, proba)
        block["threshold"] = thr
        block["fold"] = fold.k
        frames.append(block)

        fold_trade = backtest(block, cfg)          # performa trading fold ini saja
        rec = {
            "fold": fold.k,
            "train_bars": int(fold.train_end - fold.train_start),
            "test_bars": int(len(ds.y_test)),
            "test_mulai": str(block["timestamp"].iloc[0]),
            "test_akhir": str(block["timestamp"].iloc[-1]),
            "accuracy": round(float(accuracy_score(ds.y_test, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(ds.y_test, pred)), 4),
            "f1_macro": round(float(f1_score(ds.y_test, pred, average="macro",
                                             labels=[0, 1, 2], zero_division=0)), 4),
            "threshold": thr,
            "trading_aktif": thr < NO_TRADE,
            "kalibrasi": cal_table,
            "test_trades": fold_trade.get("total_posisi", 0),
            "test_roi_pct": fold_trade["roi_pct"],
            "test_sharpe": fold_trade["sharpe_ratio"],
            "test_max_dd_pct": fold_trade["max_drawdown_pct"],
            "buy_hold_pct": fold_trade["buy_hold_return_pct"],
        }
        info.append(rec)
        if save_dir is not None:
            save_fold(Path(save_dir) / f"fold_{fold.k}", model, ds.scaler, fold,
                      df_feat, thr, rec)
        if verbose:
            thr_txt = f"{thr:.2f}" if thr < NO_TRADE else "TIDAK TRADING (tanpa edge di validasi)"
            print(f"      -> accuracy {rec['accuracy']:.4f} | balanced "
                  f"{rec['balanced_accuracy']:.4f} | threshold {thr_txt}")
            print(f"      -> trading test: {rec['test_trades']} posisi | ROI "
                  f"{rec['test_roi_pct']:+.2f}% | Sharpe {rec['test_sharpe']:.2f} | "
                  f"MDD {rec['test_max_dd_pct']:.2f}% | buy&hold {rec['buy_hold_pct']:+.2f}%")

    if not frames:
        raise RuntimeError("Walk-forward tidak menghasilkan prediksi apa pun.")

    oos = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    return oos.reset_index(drop=True), info


def summarize_folds(info: list[dict]) -> dict:
    """Rata-rata + simpangan antar fold: ukuran kestabilan model lintas waktu."""
    acc = np.array([r["accuracy"] for r in info], dtype="float64")
    bal = np.array([r["balanced_accuracy"] for r in info], dtype="float64")
    f1 = np.array([r["f1_macro"] for r in info], dtype="float64")
    return {
        "n_folds": len(info),
        "accuracy_mean": round(float(acc.mean()), 4),
        "accuracy_std": round(float(acc.std()), 4),
        "accuracy_min": round(float(acc.min()), 4),
        "accuracy_max": round(float(acc.max()), 4),
        "balanced_accuracy_mean": round(float(bal.mean()), 4),
        "f1_macro_mean": round(float(f1.mean()), 4),
        "stabil": bool(acc.std() < 0.05),
        "fold_profit": int(sum(1 for r in info if r.get("test_roi_pct", 0) > 0)),
        "fold_trading_aktif": int(sum(1 for r in info if r.get("trading_aktif", True))),
        "threshold_median": float(np.median([r["threshold"] for r in info
                                             if r.get("threshold", 0) < NO_TRADE]))
        if any(r.get("threshold", 0) < NO_TRADE for r in info) else NO_TRADE,
    }
