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


@dataclass
class Config:
    # ---------------- 1. Data Collection ----------------
    symbol: str = "BTCUSDT"          # simbol Binance
    yf_symbol: str = "BTC-USD"       # simbol fallback Yahoo Finance
    interval: str = "1h"             # 15m | 1h | 4h | 1d
    history_days: int = 720          # jumlah hari histori yang diambil
    source: str = "auto"             # auto | binance | yahoo | bitstamp | synthetic | csv
    csv_path: str = ""               # dipakai bila source="csv"

    # ---------------- 2. Feature Engineering & Label ----------------
    lookback: int = 48               # jumlah candle per sampel (2 hari pada 1h)
    atr_period: int = 14
    htf_fast_days: int = 20          # konteks timeframe tinggi: tren 20 hari
    htf_slow_days: int = 50          # konteks timeframe tinggi: tren 50 hari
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
    trend_filter: bool = True        # long hanya di atas EMA 50 hari, short di bawah

    # ---------------- monitoring ----------------
    drift_psi_warn: float = 0.10
    drift_psi_alert: float = 0.25

    feature_cols: list = field(default_factory=list)  # diisi saat training

    # ------------------------------------------------------------------
    @property
    def bars_per_day(self) -> float:
        table = {"1m": 1440, "5m": 288, "15m": 96, "30m": 48,
                 "1h": 24, "2h": 12, "4h": 6, "1d": 1}
        return table.get(self.interval, 24)

    @property
    def bars_per_year(self) -> float:
        return self.bars_per_day * 365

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
