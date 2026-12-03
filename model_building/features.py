"""
TAHAP 2 — PRA-PEMROSESAN & FEATURE ENGINEERING
==============================================
Mengubah OHLCV mentah menjadi matriks fitur ternormalisasi + label 3 kelas.

Prinsip anti-kebocoran data (data leakage) yang diterapkan:
  * Semua indikator hanya memakai informasi masa lalu (rolling/ewm, tanpa center).
  * Label dibuat dari return MASA DEPAN (horizon bar), lalu baris terakhir dibuang.
  * Split kronologis (bukan acak) + purge gap sebesar `horizon` antar split,
    sehingga window train tidak pernah tumpang tindih dengan label test.
  * StandardScaler di-fit HANYA pada data train.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from shared.config import Config, CLASS_SHORT, CLASS_FLAT, CLASS_LONG


# ======================================================================
# Indikator teknikal (implementasi mandiri, tanpa dependensi tambahan)
# ======================================================================
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def average_true_range(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def bollinger_pctb(series: pd.Series, period: int = 20, k: float = 2.0) -> pd.Series:
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std()
    upper, lower = ma + k * sd, ma - k * sd
    return ((series - lower) / (upper - lower).replace(0, np.nan)).clip(-1, 2)


def stochastic_k(df: pd.DataFrame, period: int = 14) -> pd.Series:
    low = df["low"].rolling(period).min()
    high = df["high"].rolling(period).max()
    return (100 * (df["close"] - low) / (high - low).replace(0, np.nan)).fillna(50.0)


# ======================================================================
# Pembentukan fitur
# ======================================================================
def build_features(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, list[str]]:
    """Tambahkan kolom fitur + ATR + label. Mengembalikan (df, feature_cols)."""
    d = df.copy().reset_index(drop=True)
    close, high, low, vol = d["close"], d["high"], d["low"], d["volume"]

    feats: dict[str, pd.Series] = {}

    # --- 1. momentum / return multi-horizon
    logc = np.log(close)
    for n in (1, 2, 3, 6, 12, 24):
        feats[f"ret_{n}"] = logc.diff(n)

    # --- 2. posisi harga relatif terhadap moving average
    for n in (7, 21, 50, 100):
        feats[f"close_sma_{n}"] = close / close.rolling(n).mean() - 1
    feats["ema_cross"] = (close.ewm(span=12, adjust=False).mean()
                          / close.ewm(span=26, adjust=False).mean() - 1)

    # --- 3. oscillator
    feats["rsi_14"] = rsi(close, 14) / 100.0
    feats["stoch_14"] = stochastic_k(d, 14) / 100.0
    _, _, hist = macd(close)
    feats["macd_hist"] = hist / close
    feats["bb_pctb"] = bollinger_pctb(close, 20)

    # --- 4. volatilitas
    atr = average_true_range(d, cfg.atr_period)
    feats["atr_pct"] = atr / close
    feats["range_pct"] = (high - low) / close
    for n in (12, 24, 72):
        feats[f"rvol_{n}"] = logc.diff().rolling(n).std()
    feats["vol_ratio"] = (logc.diff().rolling(12).std()
                          / logc.diff().rolling(72).std().replace(0, np.nan))

    # --- 5. volume
    v_ma = vol.rolling(24).mean()
    v_sd = vol.rolling(24).std().replace(0, np.nan)
    feats["vol_z"] = ((vol - v_ma) / v_sd).clip(-5, 5)
    feats["vol_trend"] = vol.rolling(6).mean() / v_ma.replace(0, np.nan) - 1
    signed = np.sign(logc.diff()).fillna(0) * vol
    feats["obv_slope"] = (signed.rolling(24).sum()
                          / v_ma.replace(0, np.nan).rolling(24).sum())

    # --- 6. posisi dalam channel (Donchian)
    hh = high.rolling(24).max()
    ll = low.rolling(24).min()
    feats["donchian_pos"] = (close - ll) / (hh - ll).replace(0, np.nan)
    feats["dist_high_72"] = close / high.rolling(72).max() - 1
    feats["dist_low_72"] = close / low.rolling(72).min() - 1

    # --- 7. musiman (siklus jam & hari) — penting untuk kripto 24/7
    ts = pd.to_datetime(d["timestamp"], utc=True)
    hour, dow = ts.dt.hour, ts.dt.dayofweek
    feats["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    feats["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    feats["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    out = pd.concat([d, pd.DataFrame(feats, index=d.index)], axis=1)
    out["atr"] = atr

    # --- 8. LABEL: return masa depan `horizon` bar -> 3 kelas
    fwd = (logc.shift(-cfg.horizon) - logc)
    thr = cfg.label_threshold
    out["fwd_return"] = fwd
    out["label"] = np.select(
        [fwd > thr, fwd < -thr],
        [CLASS_LONG, CLASS_SHORT],
        default=CLASS_FLAT,
    ).astype("int64")

    feature_cols = list(feats.keys())

    # bersihkan: buang warm-up indikator (NaN) dan ekor tanpa label
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.iloc[:-cfg.horizon] if cfg.horizon > 0 else out
    out = out.dropna(subset=feature_cols + ["label", "atr"]).reset_index(drop=True)

    return out, feature_cols


# ======================================================================
# Windowing & split
# ======================================================================
def make_windows(values: np.ndarray, lookback: int) -> np.ndarray:
    """(n, f) -> (n-lookback+1, lookback, f) memakai sliding window."""
    if lookback <= 1:
        return values[:, None, :]
    win = np.lib.stride_tricks.sliding_window_view(values, lookback, axis=0)
    return np.transpose(win, (0, 2, 1))          # (N, lookback, f)


@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    idx_train: np.ndarray          # indeks baris df_feat untuk setiap sampel
    idx_val: np.ndarray
    idx_test: np.ndarray
    scaler: StandardScaler
    feature_cols: list[str]
    df: pd.DataFrame               # df_feat lengkap (OHLCV + fitur + atr + label)

    @property
    def input_dim(self) -> int:
        return int(np.prod(self.X_train.shape[1:]))

    def summary(self) -> str:
        def dist(y):
            c = np.bincount(y, minlength=3)
            return f"SHORT {c[0]} / FLAT {c[1]} / LONG {c[2]}"
        return (f"   train: {len(self.y_train):>6} sampel  ({dist(self.y_train)})\n"
                f"   val  : {len(self.y_val):>6} sampel  ({dist(self.y_val)})\n"
                f"   test : {len(self.y_test):>6} sampel  ({dist(self.y_test)})")


def prepare_dataset(df_feat: pd.DataFrame, feature_cols: list[str],
                    cfg: Config, flatten: bool = True) -> Dataset:
    """Scaling (fit di train) -> windowing -> split kronologis dengan purge."""
    n = len(df_feat)
    lb = cfg.lookback

    # batas split dihitung pada level baris mentah
    i_train_end = int(n * cfg.train_ratio)
    i_val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    raw = df_feat[feature_cols].to_numpy(dtype="float64")
    labels = df_feat["label"].to_numpy(dtype="int64")

    scaler = StandardScaler().fit(raw[:i_train_end])
    scaled = scaler.transform(raw)

    X_all = make_windows(scaled, lb)                 # sampel k memakai baris k..k+lb-1
    end_idx = np.arange(lb - 1, n)                   # indeks baris terakhir tiap window
    y_all = labels[end_idx]

    purge = cfg.horizon                              # hindari overlap label antar split
    m_train = end_idx < (i_train_end - purge)
    m_val = (end_idx >= i_train_end) & (end_idx < (i_val_end - purge))
    m_test = end_idx >= i_val_end

    if flatten:
        X_all = X_all.reshape(len(X_all), -1)

    return Dataset(
        X_train=X_all[m_train].astype("float32"), y_train=y_all[m_train],
        X_val=X_all[m_val].astype("float32"), y_val=y_all[m_val],
        X_test=X_all[m_test].astype("float32"), y_test=y_all[m_test],
        idx_train=end_idx[m_train], idx_val=end_idx[m_val], idx_test=end_idx[m_test],
        scaler=scaler, feature_cols=feature_cols, df=df_feat,
    )


def prepare_fold(df_feat: pd.DataFrame, feature_cols: list[str], cfg: Config,
                 fold, sequence: bool = True) -> Dataset:
    """
    Siapkan satu fold WALK-FORWARD.

    Berbeda dari `prepare_dataset` (split tunggal), fungsi ini menerima objek
    Fold berisi batas baris train/val/test, lalu:
      * men-fit StandardScaler HANYA pada blok train fold tersebut,
      * membentuk window sekuens (sampel, lookback, fitur) untuk CNN-BiGRU/LSTM,
        atau window yang diratakan untuk MLP,
      * memastikan window train tidak melewati batas blok train
        (window pertama dimulai setelah lookback-1 bar pertama blok).
    """
    raw = df_feat[feature_cols].to_numpy(dtype="float64")
    labels = df_feat["label"].to_numpy(dtype="int64")
    lb = cfg.lookback

    scaler = StandardScaler().fit(raw[fold.train_start:fold.train_end])
    scaled = scaler.transform(raw)

    X_all = make_windows(scaled, lb)
    end_idx = np.arange(lb - 1, len(df_feat))
    y_all = labels[end_idx]
    if not sequence:
        X_all = X_all.reshape(len(X_all), -1)

    # window train & val harus sepenuhnya berada di dalam bloknya sendiri
    m_train = (end_idx >= fold.train_start + lb - 1) & (end_idx < fold.train_end)
    m_val = (end_idx >= fold.val_start + lb - 1) & (end_idx < fold.val_end)
    # untuk test, window boleh memakai candle sebelum blok test (itulah yang
    # tersedia saat live trading); yang dilarang hanyalah LABEL dari masa depan
    m_test = (end_idx >= fold.test_start) & (end_idx < fold.test_end)

    return Dataset(
        X_train=X_all[m_train].astype("float32"), y_train=y_all[m_train],
        X_val=X_all[m_val].astype("float32"), y_val=y_all[m_val],
        X_test=X_all[m_test].astype("float32"), y_test=y_all[m_test],
        idx_train=end_idx[m_train], idx_val=end_idx[m_val], idx_test=end_idx[m_test],
        scaler=scaler, feature_cols=feature_cols, df=df_feat,
    )


def transform_live(df_feat: pd.DataFrame, feature_cols: list[str],
                   scaler: StandardScaler, cfg: Config,
                   flatten: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Untuk inference/simulasi: ubah seluruh df_feat menjadi X + indeks barisnya.
    Memakai scaler hasil training (tidak di-fit ulang).
    """
    scaled = scaler.transform(df_feat[feature_cols].to_numpy(dtype="float64"))
    X = make_windows(scaled, cfg.lookback)
    if flatten:
        X = X.reshape(len(X), -1)
    end_idx = np.arange(cfg.lookback - 1, len(df_feat))
    return X.astype("float32"), end_idx
