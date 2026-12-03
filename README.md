# deepBTC_learning — Pipeline Deep Learning & Simulasi Trading BTC

Pipeline lengkap untuk membangun model **Deep Neural Network (DNN)** prediksi arah
harga Bitcoin, lalu mensimulasikan hasil tradingnya di atas **data pasar real**.

Simulasi melaporkan: **profit, loss, posisi BUY, posisi SELL, stop loss**, take profit,
win rate, profit factor, max drawdown, dan perbandingan terhadap Buy & Hold.

---

## Struktur folder

Proyek dipisah menjadi dua folder kerja + satu folder modul bersama:

```
deepBTC_learning/
├── model_building/        # TAHAP 1-4 : membuat model
│   ├── data_collection.py     1. Pengumpulan data OHLCV (Binance / Yahoo)
│   ├── features.py            2. Pra-pemrosesan & feature engineering
│   ├── model_dnn.py           3. Arsitektur Deep Neural Network
│   └── train_model.py         4. Orkestrator training + evaluasi model
│
├── develop/               # TAHAP 5 + SIMULASI : memakai model
│   ├── deployment.py          Muat model, hasilkan sinyal + level SL/TP
│   ├── monitoring.py          Data drift (PSI) & performance decay
│   └── simulate_trading.py    Simulasi/backtest trading lengkap
│
├── shared/                # dipakai kedua folder di atas
│   ├── config.py              Konfigurasi terpusat (semua parameter)
│   ├── drift.py               Perhitungan PSI & baseline distribusi
│   └── viz.py                 Gaya grafik laporan
│
├── artifacts/             # keluaran training: model, scaler, config, metrics
├── data/                  # cache data pasar (CSV)
├── reports/               # grafik & laporan evaluasi + simulasi
└── logs/                  # log prediksi & riwayat drift
```

Alur kerjanya: `model_building/` **menghasilkan** isi `artifacts/`,
lalu `develop/` **mengonsumsi** `artifacts/` tersebut. Keduanya memakai
`shared/config.py` yang sama sehingga parameter training dan simulasi
tidak pernah berbeda.

| Tahap | Lokasi | Isi |
|---|---|---|
| 1. Pengumpulan Data | `model_building/data_collection.py` | Unduh OHLCV dari Binance (fallback Yahoo Finance), pembersihan, deteksi gap, cache CSV |
| 2. Pra-pemrosesan & Feature Engineering | `model_building/features.py` | 31 fitur teknikal (RSI, MACD, Bollinger %B, ATR, Donchian, volatilitas, volume, musiman), label 3 kelas, scaling, windowing, split kronologis + purge |
| 3. Deep Neural Network | `model_building/model_dnn.py` | DNN fully-connected (BatchNorm + Dropout + L2, softmax 3 kelas); opsi LSTM; backend Keras dengan fallback scikit-learn MLP |
| 4. Evaluasi Model | `model_building/train_model.py` | Accuracy, balanced accuracy, F1 macro, ROC-AUC, confusion matrix, **edge sinyal** (nilai ekonomi prediksi) |
| 5. Deployment & Monitoring | `develop/deployment.py`, `develop/monitoring.py` | Simpan/muat artifact, hasilkan sinyal + level SL/TP, pantau data drift (PSI) & performance decay |
| **Simulasi trading** | `develop/simulate_trading.py` | Backtest bar-per-bar dengan fee, slippage, stop loss, take profit, laporan PnL lengkap |

---

## Instalasi

```bash
git clone https://github.com/fhwattiheluw/deepBTC_learning.git
cd deepBTC_learning

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow bersifat opsional. Bila tidak terpasang, pipeline otomatis memakai
backend `scikit-learn` MLP (tetap jaringan 3 hidden layer) sehingga semua skrip
tetap berjalan.

---

## Cara pakai

### 1) Latih model (tahap 1–5)

```bash
# data real Binance, 2 tahun, timeframe 1 jam
python model_building/train_model.py --days 720 --interval 1h

# timeframe 4 jam, horizon prediksi 4 bar
python model_building/train_model.py --interval 4h --days 900 --horizon 4 --threshold 0.01

# uji pipeline tanpa internet (data sintetis — bukan data real)
python model_building/train_model.py --source synthetic --days 400 --epochs 40
```

Keluaran → `artifacts/` (model, scaler, config, metrics, reference_stats) dan
`reports/` (training_curve.png, confusion_matrix.png, class_report.txt).

### 2) Simulasi trading

```bash
python develop/simulate_trading.py                       # periode test (out-of-sample)
python develop/simulate_trading.py --period all          # seluruh histori
python develop/simulate_trading.py --start 2025-01-01 --end 2025-12-31
python develop/simulate_trading.py --capital 5000 --threshold 0.55 --stop-loss-atr 1.5
python develop/simulate_trading.py --no-short            # hanya posisi BUY
python develop/simulate_trading.py --verbose             # cetak setiap transaksi
```

Keluaran → `reports/trades.csv`, `equity_curve.png`, `exit_reasons.png`,
`simulation_summary.json`.

### 3) Sinyal terkini & monitoring

```bash
python develop/deployment.py --last 5        # sinyal + stop loss / take profit terkini
python develop/deployment.py --json --log    # format JSON, dicatat ke logs/predictions.csv
python develop/monitoring.py --check         # data drift (PSI) vs distribusi training
python develop/monitoring.py --performance   # akurasi bergulir dari log prediksi
```

---

## Contoh laporan simulasi

```
 MODAL & HASIL AKHIR
 Modal awal              :      10,000.00 USDT
 Modal akhir             :      11,842.30 USDT
 NET PnL                 :      +1,842.30 USDT  (+18.42%)

 POSISI
 Total posisi            :            128
 Posisi BUY  (long)      :             71   win rate 52.1%   PnL +1,204.55
 Posisi SELL (short)     :             57   win rate 47.4%   PnL +637.75
 Posisi profit / loss    :      64 / 64     win rate total 50.00%

 PROFIT & LOSS
 TOTAL PROFIT (menang)   :      +6,310.22 USDT
 TOTAL LOSS   (kalah)    :      -4,467.92 USDT
 Profit factor           :          1.412

 STOP LOSS & ALASAN KELUAR
 STOP LOSS tersentuh     :             39   (30.5% dari semua posisi)
 Kerugian dari stop loss :      -2,988.10 USDT
 TAKE PROFIT tersentuh   :             41
```

(Angka di atas hanya ilustrasi format keluaran, bukan hasil yang dijanjikan.)

---

## Parameter penting

| Parameter | Default | Keterangan |
|---|---|---|
| `--horizon` | 6 | Memprediksi return 6 bar ke depan |
| `--threshold` (training) | 0.004 | Ambang return untuk melabeli LONG/SHORT (0,4%) |
| `--lookback` | 24 | Jumlah bar histori per sampel |
| `--threshold` (simulasi) | 0.45 | Probabilitas minimum untuk membuka posisi |
| `--stop-loss-atr` | 2.0 | Stop loss = 2 × ATR dari harga entry |
| `--take-profit-atr` | 3.0 | Take profit = 3 × ATR |
| `--risk` | 0.25 | Porsi ekuitas per posisi |
| `--max-hold` | 24 | Tutup paksa setelah 24 bar |

Bila jumlah posisi terlalu banyak dan biaya fee menggerus modal, **naikkan
`--threshold`** (misal 0.55–0.65) dan/atau perbesar `--max-hold`.

---

## Catatan metodologi (yang membuat backtest ini jujur)

* **Tanpa look-ahead bias** — sinyal dihitung pada harga penutupan bar *i*,
  order dieksekusi pada harga pembukaan bar *i+1*.
* **Tanpa kebocoran data** — scaler hanya di-fit pada data train; split
  kronologis dengan *purge gap* sebesar horizon label.
* **Asumsi konservatif** — bila stop loss dan take profit tersentuh pada bar
  yang sama, stop loss dianggap kena lebih dulu.
* **Biaya nyata diperhitungkan** — fee 0,04% + slippage 0,02% pada setiap sisi
  transaksi. Pada strategi frekuensi tinggi, biaya ini sering menjadi penentu
  untung atau rugi.
* **Evaluasi di data out-of-sample** — simulasi default berjalan hanya pada
  periode test yang tidak pernah dilihat model.

---

## Peringatan

Akurasi model prediksi arah harga kripto umumnya hanya sedikit di atas tebakan
acak. Hasil backtest yang bagus **tidak** menjamin hasil di masa depan: ada
risiko overfitting, perubahan rezim pasar, serta kondisi eksekusi nyata
(likuiditas, funding rate, downtime bursa) yang tidak disimulasikan di sini.

Repositori ini untuk **riset dan edukasi**, bukan nasihat keuangan. Jangan
menjalankan modal nyata tanpa pengujian forward (paper trading) yang panjang.
