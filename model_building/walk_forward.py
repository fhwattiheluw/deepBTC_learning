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

import numpy as np
import pandas as pd

from shared.config import Config
from model_building.features import prepare_fold
from model_building.model_dnn import DNNModel, needs_sequence, resolve_backend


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
    if remaining < cfg.n_folds * (cfg.lookback + purge + 10):
        raise ValueError(
            f"Data terlalu sedikit untuk {cfg.n_folds} fold "
            f"({n_rows} bar). Tambah --days atau kurangi --n-folds.")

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
            raise ValueError(f"Blok train fold {k+1} terlalu pendek.")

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
def run_walk_forward(df_feat: pd.DataFrame, feature_cols: list[str], cfg: Config,
                     verbose: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """
    Latih ulang model di setiap fold dan kumpulkan prediksi out-of-sample.

    Return:
        oos  : DataFrame prediksi OOS tersambung (timestamp, OHLC, atr,
               p_short/p_flat/p_long, pred_label, label, fwd_return, fold)
        info : ringkasan tiap fold (jumlah bar, akurasi, dll.)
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
        model = DNNModel(cfg, ds.input_dim, backend=backend, seq_shape=seq_shape)
        model.fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val, verbose=False)

        proba = model.predict_proba(ds.X_test)
        pred = proba.argmax(axis=1)

        block = df_feat.iloc[ds.idx_test][
            ["timestamp", "open", "high", "low", "close", "volume",
             "atr", "label", "fwd_return"]].copy().reset_index(drop=True)
        block["p_short"], block["p_flat"], block["p_long"] = proba[:, 0], proba[:, 1], proba[:, 2]
        block["pred_label"] = pred
        block["confidence"] = proba.max(axis=1)
        block["fold"] = fold.k
        frames.append(block)

        acc = float(accuracy_score(ds.y_test, pred))
        rec = {
            "fold": fold.k,
            "train_bars": int(fold.train_end - fold.train_start),
            "test_bars": int(len(ds.y_test)),
            "test_mulai": str(block["timestamp"].iloc[0]),
            "test_akhir": str(block["timestamp"].iloc[-1]),
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(ds.y_test, pred)), 4),
            "f1_macro": round(float(f1_score(ds.y_test, pred, average="macro",
                                             labels=[0, 1, 2], zero_division=0)), 4),
        }
        info.append(rec)
        if verbose:
            print(f"      -> accuracy {rec['accuracy']:.4f} | "
                  f"balanced {rec['balanced_accuracy']:.4f} | "
                  f"F1 macro {rec['f1_macro']:.4f}")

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
    }
