"""
TAHAP 2 — PRA-PEMROSESAN & FEATURE ENGINEERING
==============================================
Mengubah OHLCV mentah menjadi matriks fitur ternormalisasi + label 3 kelas.

Prinsip anti-kebocoran data (data leakage) yang diterapkan:
  * Semua indikator hanya memakai informasi masa lalu (rolling/ewm, tanpa center).
  * Label dibuat dari harga MASA DEPAN (triple-barrier dalam `horizon` bar),
    lalu baris yang jendela masa depannya belum lengkap dibuang.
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


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index — kekuatan tren (bukan arah)."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = average_true_range(df, period)
    a = 1 / period
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=a, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=a, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=a, adjust=False).mean().fillna(0.0)


# ======================================================================
# Label triple-barrier (selaras dengan aturan eksekusi simulator)
# ======================================================================
def triple_barrier_labels(df: pd.DataFrame, atr: pd.Series, cfg: Config) -> np.ndarray:
    """
    Untuk setiap candle t (keputusan diambil saat close t):
        entry  = open[t+1]
        LONG   menang bila high >= entry + TP*ATR[t] SEBELUM low <= entry - SL*ATR[t]
        SHORT  menang bila low  <= entry - TP*ATR[t] SEBELUM high >= entry + SL*ATR[t]
        dalam jendela t+1 .. t+horizon.
    Bila TP dan SL tersentuh di candle yang sama -> dianggap SL (konservatif,
    sama dengan simulator). Karena TP >= SL, LONG dan SHORT tidak mungkin sama-
    sama menang, sehingga label 3 kelas selalu terdefinisi:
        2 = BUY/LONG menang, 0 = SELL/SHORT menang, 1 = HOLD (tidak ada yang menang).
    Baris yang jendelanya melewati ujung data diberi -1 (dibuang).
    """
    o = df["open"].to_numpy(dtype="float64")
    h = df["high"].to_numpy(dtype="float64")
    l = df["low"].to_numpy(dtype="float64")
    a = atr.to_numpy(dtype="float64")
    n, H = len(df), cfg.horizon

    entry = np.full(n, np.nan)
    entry[:-1] = o[1:]
    up_tp = entry + cfg.take_profit_atr * a
    up_sl = entry - cfg.stop_loss_atr * a
    dn_tp = entry - cfg.take_profit_atr * a
    dn_sl = entry + cfg.stop_loss_atr * a

    long_state = np.zeros(n, dtype="int8")    # 0 = belum, 1 = menang, -1 = kalah
    short_state = np.zeros(n, dtype="int8")

    for k in range(1, H + 1):
        hk = np.full(n, np.nan)
        lk = np.full(n, np.nan)
        hk[:n - k] = h[k:]
        lk[:n - k] = l[k:]

        open_l = long_state == 0
        sl_hit = open_l & (lk <= up_sl)
        tp_hit = open_l & ~sl_hit & (hk >= up_tp)
        long_state[sl_hit] = -1
        long_state[tp_hit] = 1

        open_s = short_state == 0
        sl_hit = open_s & (hk >= dn_sl)
        tp_hit = open_s & ~sl_hit & (lk <= dn_tp)
        short_state[sl_hit] = -1
        short_state[tp_hit] = 1

    label = np.full(n, CLASS_FLAT, dtype="int64")
    label[long_state == 1] = CLASS_LONG
    label[short_state == 1] = CLASS_SHORT
    # candle t butuh candle t+1 .. t+H; t >= n-H jendelanya belum lengkap
    # (kecuali barrier sudah tersentuh, tetapi tetap dibuang demi konsistensi)
    label[max(n - H, 0):] = -1
    return label


# ======================================================================
# Pembentukan fitur
# ======================================================================
def build_features(df: pd.DataFrame, cfg: Config,
                   keep_unlabeled: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """
    Tambahkan kolom fitur + ATR + label. Mengembalikan (df, feature_cols).

    keep_unlabeled=True mempertahankan candle terakhir yang labelnya belum bisa
    dihitung (masa depannya belum terjadi) — dipakai deployment untuk sinyal
    terkini. Training SELALU memakai keep_unlabeled=False.
    """
    d = df.copy().reset_index(drop=True)
    o, close, high, low, vol = d["open"], d["close"], d["high"], d["low"], d["volume"]
    w = cfg.windows                       # jendela fitur per timeframe (jumlah candle)

    feats: dict[str, pd.Series] = {}
    atr = average_true_range(d, cfg.atr_period)
    safe_atr = atr.replace(0, np.nan)
    logc = np.log(close)
    r1 = logc.diff()
    rvol_base = r1.rolling(w["rvol_base"]).std()

    # --- 1. ANATOMI CANDLE (bahan utama Conv1D untuk membaca pola candlestick)
    #        dinormalisasi ATR sehingga pola di harga 20k dan 100k sebanding
    body_top = np.maximum(o, close)
    body_bot = np.minimum(o, close)
    feats["c_body"] = ((close - o) / safe_atr).clip(-4, 4)
    feats["c_upper_wick"] = ((high - body_top) / safe_atr).clip(0, 4)
    feats["c_lower_wick"] = ((body_bot - low) / safe_atr).clip(0, 4)
    feats["c_range"] = ((high - low) / safe_atr).clip(0, 6)
    feats["c_clv"] = (((close - low) - (high - close))
                      / (high - low).replace(0, np.nan)).fillna(0.0)   # -1..1
    feats["c_gap"] = ((o - close.shift(1)) / safe_atr).clip(-3, 3)

    # --- 2. momentum, dinormalisasi volatilitas (stasioner lintas rezim)
    for n in w["returns"]:
        feats[f"ret_{n}"] = logc.diff(n)
        feats[f"zret_{n}"] = (logc.diff(n) / (rvol_base * np.sqrt(n))).clip(-6, 6)

    # --- 3. posisi harga relatif terhadap moving average
    for n in w["sma"]:
        feats[f"close_sma_{n}"] = close / close.rolling(n).mean() - 1
    feats["ema_cross"] = (close.ewm(span=12, adjust=False).mean()
                          / close.ewm(span=26, adjust=False).mean() - 1)

    # --- 4. KONTEKS TREN BESAR (timeframe lebih tinggi) — hanya data masa lalu
    ema_fast = close.ewm(span=w["htf_fast"], adjust=False).mean()
    ema_slow = close.ewm(span=w["htf_slow"], adjust=False).mean()
    feats["htf_dist_fast"] = close / ema_fast - 1
    feats["htf_dist_slow"] = close / ema_slow - 1
    feats["htf_fast_slope"] = ema_fast.pct_change(w["htf_slope"]) * 100
    feats["htf_slow_slope"] = ema_slow.pct_change(w["htf_slope"]) * 100
    feats["htf_rsi"] = rsi(close, w["htf_rsi"]) / 100.0
    d_hi = high.rolling(w["htf_range"]).max()
    d_lo = low.rolling(w["htf_range"]).min()
    feats["htf_range_pos"] = (close - d_lo) / (d_hi - d_lo).replace(0, np.nan)

    # --- 5. oscillator
    feats["rsi_14"] = rsi(close, 14) / 100.0
    feats["stoch_14"] = stochastic_k(d, 14) / 100.0
    macd_line, macd_sig, hist = macd(close)
    feats["macd_hist"] = hist / safe_atr
    feats["macd_line"] = macd_line / safe_atr
    feats["bb_pctb"] = bollinger_pctb(close, 20)
    feats["adx_14"] = adx(d, 14) / 100.0

    # --- 6. volatilitas & rezim
    feats["atr_pct"] = atr / close
    for n in w["rvol"]:
        feats[f"rvol_{n}"] = r1.rolling(n).std()
    feats["vol_ratio"] = (r1.rolling(w["rvol"][0]).std()
                          / r1.rolling(w["rvol"][-1]).std().replace(0, np.nan))
    # persentil ATR dalam jendela rezim: 0 = paling tenang, 1 = paling liar
    feats["atr_regime"] = (atr / close).rolling(w["atr_regime"]).rank(pct=True)

    # --- 7. volume
    v_ma = vol.rolling(w["vol_ma"]).mean()
    v_sd = vol.rolling(w["vol_ma"]).std().replace(0, np.nan)
    feats["vol_z"] = ((vol - v_ma) / v_sd).clip(-5, 5)
    feats["vol_trend"] = vol.rolling(w["vol_trend"]).mean() / v_ma.replace(0, np.nan) - 1
    signed = np.sign(r1).fillna(0) * vol
    feats["obv_slope"] = (signed.rolling(w["obv"]).sum()
                          / v_ma.replace(0, np.nan).rolling(w["obv"]).sum())

    # --- 8. struktur pasar (Donchian / jarak ke high-low)
    hh = high.rolling(w["donchian"]).max()
    ll = low.rolling(w["donchian"]).min()
    feats["donchian_pos"] = (close - ll) / (hh - ll).replace(0, np.nan)
    feats[f"dist_high_{w['dist']}"] = close / high.rolling(w["dist"]).max() - 1
    feats[f"dist_low_{w['dist']}"] = close / low.rolling(w["dist"]).min() - 1

    # --- 9. musiman: jam (sesi Asia/Eropa/AS), hari, bulan dalam setahun
    ts = pd.to_datetime(d["timestamp"], utc=True)
    if "hour" in w["seasonal"]:
        feats["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
        feats["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    if "dow" in w["seasonal"]:
        feats["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
        feats["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
    if "moy" in w["seasonal"]:
        feats["moy_sin"] = np.sin(2 * np.pi * (ts.dt.month - 1) / 12)
        feats["moy_cos"] = np.cos(2 * np.pi * (ts.dt.month - 1) / 12)

    out = pd.concat([d, pd.DataFrame(feats, index=d.index)], axis=1)
    out["atr"] = atr
    # EMA lambat dipakai juga oleh filter tren pada simulator
    out["trend_ema"] = ema_slow

    # --- LABEL
    fwd = logc.shift(-cfg.horizon) - logc
    out["fwd_return"] = fwd
    if cfg.label_mode == "triple_barrier":
        out["label"] = triple_barrier_labels(d, atr, cfg)
    else:
        thr = cfg.label_threshold
        lab = np.select([fwd > thr, fwd < -thr], [CLASS_LONG, CLASS_SHORT],
                        default=CLASS_FLAT).astype("int64")
        lab[fwd.isna().to_numpy()] = -1
        out["label"] = lab

    feature_cols = list(feats.keys())

    # warm-up: indikator jendela panjang butuh histori agar tidak bias
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.iloc[w["warmup"]:]
    if not keep_unlabeled:
        out = out[out["label"] >= 0]
    out = out.dropna(subset=feature_cols + ["atr"]).reset_index(drop=True)

    return out, feature_cols


# ======================================================================
# Windowing & split
# ======================================================================
def make_windows(values: np.ndarray, lookback: int) -> np.ndarray:
    """(n, f) -> (n-lookback+1, lookback, f) memakai sliding window (VIEW, tanpa salin)."""
    if lookback <= 1:
        return values[:, None, :]
    win = np.lib.stride_tricks.sliding_window_view(values, lookback, axis=0)
    return np.transpose(win, (0, 2, 1))          # (N, lookback, f)


def _take(windows: np.ndarray, mask: np.ndarray, sequence: bool) -> np.ndarray:
    """
    Ambil sampel terpilih dari view window, lalu (bila perlu) ratakan.
    Urutan ini penting: meratakan seluruh view dulu akan menyalin SEMUA window
    (51k x 2400 x 8 byte = ~1 GB untuk 6 tahun data 1h) sebelum disaring.
    """
    X = np.ascontiguousarray(windows[mask], dtype="float32")
    return X if sequence else X.reshape(len(X), -1)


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
    scaled = scaler.transform(raw).astype("float32")

    X_all = make_windows(scaled, lb)                 # sampel k memakai baris k..k+lb-1
    end_idx = np.arange(lb - 1, n)                   # indeks baris terakhir tiap window
    y_all = labels[end_idx]

    purge = cfg.horizon                              # hindari overlap label antar split
    m_train = (end_idx < (i_train_end - purge))
    m_val = (end_idx >= i_train_end + lb - 1) & (end_idx < (i_val_end - purge))
    m_test = end_idx >= i_val_end
    seq = not flatten

    return Dataset(
        X_train=_take(X_all, m_train, seq), y_train=y_all[m_train],
        X_val=_take(X_all, m_val, seq), y_val=y_all[m_val],
        X_test=_take(X_all, m_test, seq), y_test=y_all[m_test],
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
    scaled = scaler.transform(raw).astype("float32")

    X_all = make_windows(scaled, lb)
    end_idx = np.arange(lb - 1, len(df_feat))
    y_all = labels[end_idx]

    # window train & val harus sepenuhnya berada di dalam bloknya sendiri
    m_train = (end_idx >= fold.train_start + lb - 1) & (end_idx < fold.train_end)
    m_val = (end_idx >= fold.val_start + lb - 1) & (end_idx < fold.val_end)
    # untuk test, window boleh memakai candle sebelum blok test (itulah yang
    # tersedia saat live trading); yang dilarang hanyalah LABEL dari masa depan
    m_test = (end_idx >= fold.test_start) & (end_idx < fold.test_end)

    return Dataset(
        X_train=_take(X_all, m_train, sequence), y_train=y_all[m_train],
        X_val=_take(X_all, m_val, sequence), y_val=y_all[m_val],
        X_test=_take(X_all, m_test, sequence), y_test=y_all[m_test],
        idx_train=end_idx[m_train], idx_val=end_idx[m_val], idx_test=end_idx[m_test],
        scaler=scaler, feature_cols=feature_cols, df=df_feat,
    )


def transform_live(df_feat: pd.DataFrame, feature_cols: list[str],
                   scaler: StandardScaler, cfg: Config, flatten: bool = True,
                   rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Untuk inference/simulasi: ubah df_feat menjadi X + indeks baris tiap sampel.
    Memakai scaler hasil training (tidak di-fit ulang). `rows` (mask boolean
    sepanjang df_feat) membatasi sampel ke baris tertentu, mis. satu periode fold.
    """
    scaled = scaler.transform(df_feat[feature_cols].to_numpy(dtype="float64")).astype("float32")
    X = make_windows(scaled, cfg.lookback)
    end_idx = np.arange(cfg.lookback - 1, len(df_feat))
    mask = np.ones(len(end_idx), dtype=bool) if rows is None else np.asarray(rows)[end_idx]
    return _take(X, mask, not flatten), end_idx[mask]
