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
    source: str = "auto"             # auto | binance | yahoo | synthetic | csv
    csv_path: str = ""               # dipakai bila source="csv"

    # ---------------- 2. Feature Engineering ----------------
    lookback: int = 24               # jumlah bar histori per sampel (window)
    horizon: int = 6                 # prediksi return n bar ke depan
    label_threshold: float = 0.004   # ambang return untuk kelas LONG/SHORT (0.4%)
    atr_period: int = 14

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
    batch_size: int = 128
    epochs: int = 120
    patience: int = 15
    random_state: int = 42

    # ---------------- 4. Evaluasi / split ----------------
    validation: str = "walkforward"  # walkforward | holdout
    n_folds: int = 5                 # jumlah fold walk-forward
    wf_scheme: str = "expanding"     # expanding (anchored) | rolling (sliding)
    wf_val_ratio: float = 0.15       # porsi blok train yang dipakai sebagai validasi
    train_ratio: float = 0.70        # dipakai bila validation="holdout"
    val_ratio: float = 0.15          # sisanya = test (out-of-sample)

    # ---------------- 5. Simulasi trading ----------------
    initial_capital: float = 10_000.0
    risk_per_trade: float = 0.25     # porsi ekuitas per posisi (0.25 = 25%)
    fee_rate: float = 0.0004         # 0.04% taker fee per sisi
    slippage: float = 0.0002         # 0.02% slippage per sisi
    prob_threshold: float = 0.45     # probabilitas minimum untuk membuka posisi
    stop_loss_atr: float = 2.0       # stop loss = n x ATR dari harga entry
    take_profit_atr: float = 3.0     # take profit = n x ATR dari harga entry
    max_hold_bars: int = 24          # tutup paksa setelah n bar
    allow_short: bool = True         # izinkan posisi SELL (short)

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
        data["hidden_units"] = tuple(data.get("hidden_units", (256, 128, 64)))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


# label encoding dipakai di seluruh pipeline
CLASS_SHORT, CLASS_FLAT, CLASS_LONG = 0, 1, 2
CLASS_NAMES = {CLASS_SHORT: "SELL/SHORT", CLASS_FLAT: "FLAT/HOLD", CLASS_LONG: "BUY/LONG"}
