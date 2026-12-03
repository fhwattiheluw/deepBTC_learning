"""
config.py — Konfigurasi terpusat untuk pipeline BTC Deep Learning Trading.

Semua tahap pipeline (data collection -> feature engineering -> DNN ->
evaluasi -> deployment/monitoring -> simulasi) membaca konfigurasi dari sini,
sehingga hasil training dan simulasi selalu konsisten.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

# ---------------------------------------------------------------- direktori
ROOT = Path(__file__).resolve().parent.parent   # akar proyek (satu level di atas shared/)
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
LOG_DIR = ROOT / "logs"

for _d in (DATA_DIR, ARTIFACT_DIR, REPORT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ======================================================================
# TIMEFRAME
# ======================================================================
# freq     : alias kalender pandas (candle 1W mulai Senin 00:00 UTC seperti
#            Binance; candle 1M mulai tanggal 1 00:00 UTC)
# binance  : nama interval di API Binance
# yahoo    : nama interval di Yahoo Finance (None = tidak tersedia)
TIMEFRAMES = {
    "1h": {"freq": "h", "binance": "1h", "yahoo": "1h", "bars_per_year": 24 * 365,
           "label": "1 jam"},
    "4h": {"freq": "4h", "binance": "4h", "yahoo": None, "bars_per_year": 6 * 365,
           "label": "4 jam"},
    "1d": {"freq": "D", "binance": "1d", "yahoo": "1d", "bars_per_year": 365,
           "label": "1 hari"},
    "1w": {"freq": "W-MON", "binance": "1w", "yahoo": "1wk", "bars_per_year": 365 / 7,
           "label": "1 minggu"},
    "1M": {"freq": "MS", "binance": "1M", "yahoo": "1mo", "bars_per_year": 12,
           "label": "1 bulan"},
}

_ALIASES = {"1h": "1h", "1H": "1h", "60m": "1h",
            "4h": "4h", "4H": "4h",
            "1d": "1d", "1D": "1d", "D": "1d",
            "1w": "1w", "1W": "1w", "W": "1w", "1wk": "1w",
            "1M": "1M", "1mo": "1M", "1MO": "1M", "1Mo": "1M", "M": "1M"}


def normalize_interval(interval: str) -> str:
    """'4H' -> '4h', '1D' -> '1d', '1W' -> '1w', '1M'/'1mo' -> '1M' (bulan).
    '1m' (huruf kecil) adalah 1 MENIT dan tidak didukung."""
    key = str(interval).strip()
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"timeframe '{interval}' tidak didukung. Pilih: 1h, 4H, 1D, 1W, 1M"
                     + (" ('1m' = 1 menit; untuk 1 bulan tulis 1M)" if key == "1m" else ""))


def interval_offset(interval: str):
    """DateOffset satu candle (kalender-aware: 1M = satu bulan kalender)."""
    from pandas.tseries.frequencies import to_offset
    return to_offset(TIMEFRAMES[normalize_interval(interval)]["freq"])


# Jendela fitur dalam JUMLAH CANDLE. Indikator klasik (RSI 14, SMA 50, ...)
# memang dihitung per candle di timeframe apa pun; yang berbeda per timeframe
# adalah jendela panjang (konteks tren besar, rezim volatilitas) dan musiman.
# Profil 1h WAJIB tetap identik dengan versi sebelumnya agar model 1h yang
# sudah tersimpan menghasilkan fitur yang sama persis.
WINDOWS_1H = {
    "returns": [1, 3, 6, 12, 24, 72], "rvol_base": 24, "sma": [21, 50, 100],
    "htf_fast": 480, "htf_slow": 1200, "htf_slope": 24, "htf_rsi": 336, "htf_range": 480,
    "rvol": [12, 24, 72], "atr_regime": 720, "vol_ma": 24, "vol_trend": 6, "obv": 24,
    "donchian": 24, "dist": 72, "seasonal": ["hour", "dow"], "warmup": 720,
}

# Horizon label: dengan TP 3xATR dan SL 2xATR, peluang barrier tersentuh
# ditentukan oleh JUMLAH CANDLE (ATR diukur per candle), bukan lamanya waktu.
# Di data BTC 8 tahun, ~24 candle memberi label seimbang di 1h/4H/1D
# (HOLD 40-48%); horizon 10 candle di 1D menghasilkan HOLD 70% sehingga model
# hampir tidak pernah memberi sinyal.
PROFILES = {
    # 1h: 2 hari input, label 1 hari; tren besar = EMA 20/50 hari
    "1h": {"lookback": 48, "horizon": 24, "cooldown_bars": 6, "n_folds": 5,
           "min_val_trades": 12, "windows": WINDOWS_1H},
    # 4h: 7 hari input, label 4 hari; tren besar = EMA 20/50 hari
    "4h": {"lookback": 42, "horizon": 24, "cooldown_bars": 2, "n_folds": 5,
           "min_val_trades": 12,
           "windows": {"returns": [1, 3, 6, 12, 30, 90], "rvol_base": 30,
                       "sma": [21, 50, 100], "htf_fast": 120, "htf_slow": 300,
                       "htf_slope": 6, "htf_rsi": 84, "htf_range": 120,
                       "rvol": [6, 30, 90], "atr_regime": 180, "vol_ma": 30,
                       "vol_trend": 6, "obv": 30, "donchian": 30, "dist": 90,
                       "seasonal": ["hour", "dow"], "warmup": 300}},
    # 1D: 30 hari input, label 24 hari; tren besar = EMA 50/200 hari (klasik)
    "1d": {"lookback": 30, "horizon": 24, "cooldown_bars": 1, "n_folds": 4,
           "min_val_trades": 5, "conv_filters": (32, 64), "gru_units": (32, 16),
           "dense_units": (32,), "batch_size": 64,
           "windows": {"returns": [1, 3, 5, 10, 20, 60], "rvol_base": 20,
                       "sma": [20, 50, 100], "htf_fast": 50, "htf_slow": 200,
                       "htf_slope": 5, "htf_rsi": 70, "htf_range": 100,
                       "rvol": [5, 20, 60], "atr_regime": 120, "vol_ma": 20,
                       "vol_trend": 5, "obv": 20, "donchian": 20, "dist": 60,
                       "seasonal": ["dow", "moy"], "warmup": 200}},
    # 1W: 16 minggu input, label 16 minggu; tren besar = EMA 26/52 minggu
    "1w": {"lookback": 16, "horizon": 16, "cooldown_bars": 0, "n_folds": 2,
           "min_val_trades": 2, "conv_filters": (16, 32), "gru_units": (16, 8),
           "dense_units": (16,), "batch_size": 32,
           "windows": {"returns": [1, 2, 4, 8, 13, 26], "rvol_base": 8,
                       "sma": [10, 20, 40], "htf_fast": 26, "htf_slow": 52,
                       "htf_slope": 4, "htf_rsi": 26, "htf_range": 52,
                       "rvol": [4, 8, 26], "atr_regime": 52, "vol_ma": 8,
                       "vol_trend": 4, "obv": 8, "donchian": 8, "dist": 26,
                       "seasonal": ["moy"], "warmup": 52}},
    # 1M: 6 bulan input, label 6 bulan; tren besar = EMA 12/24 bulan
    "1M": {"lookback": 6, "horizon": 6, "cooldown_bars": 0, "n_folds": 2,
           "min_val_trades": 2, "conv_filters": (16, 32), "gru_units": (16, 8),
           "dense_units": (16,), "batch_size": 16,
           "windows": {"returns": [1, 2, 3, 6, 12], "rvol_base": 6,
                       "sma": [3, 6, 12], "htf_fast": 12, "htf_slow": 24,
                       "htf_slope": 1, "htf_rsi": 12, "htf_range": 24,
                       "rvol": [3, 6, 12], "atr_regime": 24, "vol_ma": 6,
                       "vol_trend": 3, "obv": 6, "donchian": 6, "dist": 12,
                       "seasonal": ["moy"], "warmup": 24}},
}


@dataclass
class Config:
    # ---------------- 1. Data Collection ----------------
    symbol: str = "BTCUSDT"          # simbol Binance
    yf_symbol: str = "BTC-USD"       # simbol fallback Yahoo Finance
    interval: str = "1h"             # 1h | 4h | 1d | 1w | 1M (alias 4H, 1D, 1W)
    history_days: int = 2922         # 8 tahun terakhir
    source: str = "auto"             # auto | binance | yahoo | bitstamp | synthetic | csv
    csv_path: str = ""               # dipakai bila source="csv"

    # ---------------- 2. Feature Engineering & Label ----------------
    lookback: int = 48               # jumlah candle per sampel (2 hari pada 1h)
    atr_period: int = 14
    # jendela fitur dalam jumlah candle (lihat PROFILES); default = profil 1h
    windows: dict = field(default_factory=lambda: {k: (list(v) if isinstance(v, list) else v)
                                                   for k, v in WINDOWS_1H.items()})
    # Label TRIPLE-BARRIER: untuk setiap candle t, bayangkan entry di OPEN t+1
    # (persis seperti simulator). LONG = harga menyentuh TP (take_profit_atr x ATR)
    # sebelum SL (stop_loss_atr x ATR) dalam `horizon` bar; SHORT = kebalikannya;
    # HOLD = tidak ada yang menang. Jadi model belajar hal yang SAMA dengan yang
    # menentukan untung-rugi agen, bukan sekadar arah return n bar.
    label_mode: str = "triple_barrier"   # triple_barrier | fixed_horizon
    horizon: int = 24                # batas vertikal barrier (= max_hold_bars)
    label_threshold: float = 0.004   # hanya untuk label_mode="fixed_horizon"

    # ---------------- 3. Model DNN ----------------
    backend: str = "auto"            # auto | keras | sklearn
    arch: str = "cnn_bigru"          # cnn_bigru | lstm | mlp
    # --- CNN-BiGRU: Conv1D membaca pola candlestick lokal,
    #     BiGRU menganalisis tren dua arah, Dense -> softmax 3 kelas
    conv_filters: tuple = (64, 128)  # jumlah filter tiap lapisan Conv1D
    conv_kernel: int = 3             # lebar kernel (jumlah candle per pola lokal)
    conv_pool: int = 2               # MaxPooling antar blok konvolusi
    gru_units: tuple = (96, 48)      # unit tiap lapisan BiGRU (bidirectional)
    dense_units: tuple = (64,)       # lapisan Dense sebelum output
    hidden_units: tuple = (256, 128, 64)   # dipakai arch="mlp" / fallback sklearn
    dropout: float = 0.3
    recurrent_dropout: float = 0.0   # >0 memperlambat training secara signifikan
    l2_reg: float = 1e-4
    learning_rate: float = 7e-4
    batch_size: int = 256
    epochs: int = 60
    patience: int = 6
    random_state: int = 42
    ensemble: int = 3                # rata-rata probabilitas K model (seed berbeda)

    # ---------------- 4. Evaluasi / split ----------------
    validation: str = "walkforward"  # walkforward | holdout
    n_folds: int = 5                 # jumlah fold walk-forward
    wf_scheme: str = "expanding"     # expanding (anchored) | rolling (sliding)
    wf_val_ratio: float = 0.15       # porsi blok train yang dipakai sebagai validasi
    train_ratio: float = 0.70        # blok in-sample awal (fold 1) / holdout
    val_ratio: float = 0.15          # sisanya = test (out-of-sample)
    # threshold probabilitas dipilih ulang di BLOK VALIDASI tiap fold
    # (tidak pernah melihat blok test) -> menghindari threshold hasil "ngintip"
    calibrate_threshold: bool = True
    threshold_grid: tuple = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
    min_val_trades: int = 12         # threshold dgn transaksi < ini diabaikan
    skip_no_edge: bool = True        # fold tanpa edge di validasi -> tidak trading

    # ---------------- 5. Simulasi trading ----------------
    initial_capital: float = 10_000.0
    fee_rate: float = 0.0004         # 0.04% taker fee per sisi
    slippage: float = 0.0002         # 0.02% slippage per sisi
    prob_threshold: float = 0.50     # default; ditimpa hasil kalibrasi per fold
    min_edge: float = 0.05           # p(arah) harus > p(arah lawan) + min_edge
    stop_loss_atr: float = 2.0       # stop loss = n x ATR dari harga entry
    take_profit_atr: float = 3.0     # take profit = n x ATR (R:R = 1.5)
    max_hold_bars: int = 24          # tutup paksa setelah n bar (= horizon label)
    allow_short: bool = True         # izinkan posisi SELL (short)
    # --- ukuran posisi (position sizing) ---
    sizing: str = "risk"             # risk = risiko tetap % ekuitas; fixed = notional %
    risk_pct: float = 0.01           # rugi maks per posisi bila SL kena (1% ekuitas)
    max_notional: float = 1.0        # batas notional = 1.0 x ekuitas (tanpa leverage)
    risk_per_trade: float = 0.25     # porsi ekuitas per posisi bila sizing="fixed"
    # --- manajemen posisi ---
    # Default NONAKTIF: label triple-barrier didefinisikan dengan SL/TP tetap,
    # jadi eksekusi harus sama agar model memprediksi hal yang benar-benar
    # dialami agen. Breakeven di 1R dengan TP di 1.5R juga memotong banyak
    # posisi yang seharusnya mencapai TP. Aktifkan hanya bila TP diperlebar
    # (mis. take_profit_atr >= 4) atau TP dimatikan dan diganti trailing.
    breakeven_r: float = 0.0         # pindah SL ke harga entry setelah untung nR (0=off)
    trail_atr: float = 0.0           # trailing stop n x ATR setelah breakeven (0=off)
    cooldown_bars: int = 6           # jeda n bar setelah kena stop loss
    trend_filter: bool = True        # long hanya di atas EMA tren besar, short di bawah

    # ---------------- monitoring ----------------
    drift_psi_warn: float = 0.10
    drift_psi_alert: float = 0.25

    feature_cols: list = field(default_factory=list)  # diisi saat training

    # ------------------------------------------------------------------
    @classmethod
    def for_timeframe(cls, interval: str = "1h", **overrides) -> "Config":
        """
        Config dengan parameter yang sesuai timeframe. Argumen bernilai None
        diabaikan, sehingga CLI cukup meneruskan semua opsinya.
        """
        tf = normalize_interval(interval)
        params = {k: v for k, v in PROFILES[tf].items()}
        params["windows"] = {k: (list(v) if isinstance(v, list) else v)
                             for k, v in params["windows"].items()}
        params["max_hold_bars"] = params["horizon"]
        params.update({k: v for k, v in overrides.items() if v is not None})
        params["interval"] = tf
        return cls(**params)

    @property
    def timeframe_label(self) -> str:
        return TIMEFRAMES.get(self.interval, {}).get("label", self.interval)

    @property
    def bars_per_year(self) -> float:
        return float(TIMEFRAMES[normalize_interval(self.interval)]["bars_per_year"])

    @property
    def bars_per_day(self) -> float:
        return self.bars_per_year / 365

    def save(self, path: Path | str) -> None:
        data = asdict(self)
        data["hidden_units"] = list(self.hidden_units)
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        data = {k: v for k, v in data.items() if k in known}
        for k, v in data.items():               # list JSON -> tuple seperti default
            if isinstance(v, list) and k != "feature_cols":
                data[k] = tuple(v)
        return cls(**data)


def json_safe(obj):
    """
    Ubah NaN/Infinity menjadi null agar file JSON valid secara standar
    (json.dumps bawaan menulis NaN/Infinity yang ditolak parser lain).
    """
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):        # skalar numpy
        return json_safe(obj.item())
    return obj


def dump_json(path: Path | str, obj, **kw) -> None:
    Path(path).write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False, **kw),
                          encoding="utf-8")


# label encoding dipakai di seluruh pipeline
CLASS_SHORT, CLASS_FLAT, CLASS_LONG = 0, 1, 2
CLASS_NAMES = {CLASS_SHORT: "SELL/SHORT", CLASS_FLAT: "FLAT/HOLD", CLASS_LONG: "BUY/LONG"}
