# deepBTC_learning — Pipeline Deep Learning & Simulasi Trading BTC

Pipeline lengkap untuk membangun model **CNN-BiGRU** prediksi arah harga Bitcoin,
diuji dengan **Walk-Forward Validation**, lalu disimulasikan di atas **data pasar real**.

Simulasi melaporkan: **profit, loss, posisi BUY, posisi SELL, stop loss**, take profit,
win rate, profit factor, serta evaluasi akhir **ROI, Sharpe Ratio, dan Maximum Drawdown**.

## Alur singkat input → output

```
1. INPUT     Matriks fitur (OHLCV + RSI + MACD + ATR + ...) selama N candle terakhir
                                  |
                                  v
2. MODEL     Conv1D   -> membaca pola candlestick lokal (kernel 3 candle)
   CNN-BiGRU BiGRU    -> menganalisis tren dua arah di dalam window
             Dense    -> probabilitas sinyal [SELL, HOLD, BUY]
                                  |
                                  v
3. EKSEKUSI  Agen simulasi membuka/menutup posisi sesuai sinyal + aturan risiko
   & EVALUASI(stop loss & take profit berbasis ATR, fee, slippage)
                                  |
                                  v
             ROI  |  Sharpe Ratio  |  Maximum Drawdown  +  log tiap transaksi
```

Pengujian memakai **Walk-Forward Validation**, bukan pembagian acak, supaya model
tidak pernah melihat data masa depan (*data leakage*).

---

## Desain dari sudut pandang trader

Arsitektur jaringan hanyalah sebagian kecil dari sistem trading yang menguntungkan.
Bagian yang paling menentukan justru apa yang dipelajari model, kapan agen boleh
masuk pasar, dan berapa besar risikonya. Rinciannya:

| Komponen | Apa yang dilakukan | Kenapa penting |
|---|---|---|
| **Label triple-barrier** | Label = apakah TP (3×ATR) tersentuh sebelum SL (2×ATR) dalam `horizon` candle (24 jam pada 1h), dengan entry di open candle berikutnya | Model belajar persis hal yang menentukan untung-rugi agen, bukan sekadar "naik/turun 0,4% dalam 6 jam" |
| **Anatomi candle** | Body, upper/lower wick, range, close-location, gap — dinormalisasi ATR | Bahan baku Conv1D untuk membaca pola candlestick; pola di harga 20k dan 100k jadi sebanding |
| **Konteks timeframe tinggi** | Jarak ke EMA 20/50 hari, kemiringannya, RSI harian, posisi dalam range 20 hari | Setup di 1 jam bermakna beda saat tren harian naik vs turun |
| **Rezim volatilitas** | ADX, persentil ATR 30 hari, return ternormalisasi volatilitas | Model tahu sedang di pasar tenang atau liar |
| **Ensemble seed** | Rata-rata K model dengan inisialisasi berbeda | Meredam varians — dua training CNN-BiGRU bisa memberi sinyal cukup berbeda |
| **Kalibrasi threshold per fold** | Threshold dipilih di blok validasi berdasarkan SQN; fold tanpa edge → tidak trading | Tidak ada threshold hasil "ngintip" data test; tidak ada edge, tidak masuk pasar |
| **Sizing berbasis risiko** | Ukuran posisi dihitung agar SL = 1% ekuitas | Volatilitas tinggi → posisi kecil; satu loss tidak pernah menghancurkan akun |
| **SL/TP tetap = definisi label** | Eksekusi memakai SL 2×ATR dan TP 3×ATR yang sama dengan label; breakeven/trailing tersedia tetapi nonaktif | Model memprediksi persis hal yang dialami agen. Breakeven di 1R dengan TP di 1,5R memotong banyak posisi yang seharusnya kena TP |
| **Cooldown** | Jeda 6 candle setelah stop loss | Mencegah "revenge trading" di pasar sideways |
| **Filter tren** | BUY hanya di atas EMA tren besar (50 hari di 1h/4H, 200 hari di 1D), SELL hanya di bawah | "Trade with the trend" |
| **Satu aturan keputusan** | Simulator, kalibrasi, dan sinyal live memakai fungsi `decide()` yang sama | Yang di-backtest = yang dijalankan di live |

## Struktur folder

Proyek dipisah menjadi dua folder kerja + satu folder modul bersama:

```
deepBTC_learning/
├── model_building/        # TAHAP 1-4 : membuat model
│   ├── data_collection.py     1. Pengumpulan data OHLCV (Binance / Yahoo)
│   ├── features.py            2. Pra-pemrosesan & feature engineering
│   ├── model_dnn.py           3. Arsitektur CNN-BiGRU (Conv1D + BiGRU + Dense)
│   ├── walk_forward.py        4. Walk-Forward Validation (fold antiwaktu)
│   └── train_model.py            Orkestrator training + evaluasi model
│
├── develop/               # TAHAP 5 + SIMULASI : memakai model
│   ├── deployment.py          Muat model, hasilkan sinyal + level SL/TP
│   ├── monitoring.py          Data drift (PSI) & performance decay
│   └── simulate_trading.py    Simulasi/backtest trading lengkap
│
├── shared/                # dipakai kedua folder di atas
│   ├── config.py              Konfigurasi terpusat (semua parameter)
│   ├── backtest.py            Mesin eksekusi agen + manajemen risiko + metrik
│   ├── drift.py               Perhitungan PSI & baseline distribusi
│   ├── registry.py            Penyimpanan model berversi (models/)
│   └── viz.py                 Gaya grafik laporan
│
├── models/                # MODEL TERSIMPAN, satu folder per training
│   ├── LATEST                 nama run yang dipakai otomatis
│   └── <run>/                 final/ + folds/fold_k/ + config + manifest
├── data/                  # cache data pasar (CSV)
├── reports/               # grafik & laporan evaluasi + simulasi
├── logs/                  # log prediksi & riwayat drift
└── tests/                 # tes otomatis (pytest)
```

Alur kerjanya: `model_building/` **menghasilkan** model di `models/<run>/`,
lalu `develop/` **memuat** model tersebut dari disk. Keduanya memakai
`shared/config.py` yang sama sehingga parameter training dan simulasi
tidak pernah berbeda.

| Tahap | Lokasi | Isi |
|---|---|---|
| 1. Pengumpulan Data | `model_building/data_collection.py` | Unduh OHLCV dari Binance (fallback Yahoo Finance), pembersihan, deteksi gap, cache CSV |
| 2. Pra-pemrosesan & Feature Engineering | `model_building/features.py` | 50 fitur: anatomi candle, momentum ternormalisasi volatilitas, konteks timeframe harian, RSI, MACD, ADX, Bollinger %B, ATR & rezim volatilitas, volume, struktur pasar, musiman; **label triple-barrier**; scaling, windowing, purge |
| 3. Deep Neural Network | `model_building/model_dnn.py` | **CNN-BiGRU** (ensemble K seed): Conv1D(64) → Conv1D(128) → BiGRU(96) → BiGRU(48) → Dense(64) → softmax 3 kelas, dengan BatchNorm + Dropout + L2. Alternatif: `lstm`, `mlp`; fallback scikit-learn MLP bila TensorFlow tidak ada |
| 4. Evaluasi Model | `model_building/walk_forward.py`, `train_model.py` | **Walk-Forward Validation** (expanding/rolling + purge gap), kalibrasi threshold di validasi tiap fold (SQN), ROI/Sharpe/MDD per fold, confusion matrix OOS |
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
# default: timeframe 1 jam, 8 tahun data terakhir, CNN-BiGRU + walk-forward
python model_building/train_model.py

# ganti timeframe: 1h | 4H | 1D | 1W | 1M  (parameter lain otomatis dari profil)
python model_building/train_model.py --timeframe 4H
python model_building/train_model.py --timeframe 1D --years 8

# ubah jumlah tahun data
python model_building/train_model.py --timeframe 1D --years 12

# skema rolling (panjang blok train tetap) dengan 8 fold
python model_building/train_model.py --wf-scheme rolling --n-folds 8

# arsitektur lain, atau validasi holdout tunggal (cara lama)
python model_building/train_model.py --arch lstm
python model_building/train_model.py --arch mlp --validation holdout

# bila API bursa diblokir: data BTC/USD asli Bitstamp yang di-hosting di GitHub
python model_building/train_model.py --timeframe 4H --source bitstamp

# uji pipeline tanpa internet (data sintetis — bukan data real)
python model_building/train_model.py --source synthetic --days 400 --epochs 2 --ensemble 1
```

Keluaran → folder model baru `models/<tanggal>_<simbol>_<interval>_<arsitektur>/`
(lihat [Model tersimpan](#model-tersimpan)) dan `reports/` (training_curve.png,
confusion_matrix.png, walkforward_folds.png, class_report.txt). Training baru
tidak pernah menimpa model lama; `models/LATEST` menunjuk ke yang terbaru.

Yang dilakukan walk-forward di balik layar:

```
fold 1:  [=== train ===][val][purge][ test ]
fold 2:  [===== train =====][val][purge][ test ]
fold 3:  [======= train =======][val][purge][ test ]
                                      waktu ---->
```

Scaler **dan** bobot model dilatih ulang dari nol di tiap fold, hanya dengan data
sebelum blok ujinya. Model setiap fold **disimpan**, sehingga simulasi bisa
memuatnya lagi dan memprediksi periode ujinya masing-masing.

### 2) Simulasi trading dengan model tersimpan

```bash
python develop/simulate_trading.py                       # model fold, data historis (default)
python develop/simulate_trading.py --mode forward        # model final, data SETELAH training
python develop/simulate_trading.py --mode replay         # prediksi saat training (cepat)
python develop/simulate_trading.py --model <nama_run>    # pilih model lain dari models/
python develop/simulate_trading.py --start 2025-06-01 --end 2025-12-31
python develop/simulate_trading.py --capital 5000 --threshold 0.55 --stop-loss-atr 1.5
python develop/simulate_trading.py --no-short            # hanya posisi BUY
python develop/simulate_trading.py --verbose             # cetak setiap transaksi
```

Keluaran → `reports/trades.csv`, `equity_curve.png`, `exit_reasons.png`,
`simulation_summary.json`.

### Model tersimpan

Setiap training menyimpan paket model lengkap yang bisa dipakai ulang kapan saja:

```
models/20261203_084015_BTCUSDT_1h_cnn_bigru/
├── manifest.json          ringkasan: periode data, fold, threshold, hasil, ukuran file
├── config.json            semua parameter (fitur, label, risiko)
├── metrics.json           evaluasi lengkap
├── reference_stats.json   baseline distribusi fitur (monitoring drift)
├── wf_predictions.csv     prediksi out-of-sample yang dibuat saat training
├── final/                 model final (dilatih seluruh data) + scaler
│   └── member_0..2/       3 anggota ensemble CNN-BiGRU (.keras)
└── folds/
    └── fold_1..4/         model setiap fold + scaler + fold.json (periode & threshold)
```

| Mode simulasi | Model yang dimuat | Periode | Kenapa jujur |
|---|---|---|---|
| `walkforward` (default) | model setiap fold | periode test fold masing-masing | tiap model hanya memprediksi data yang belum pernah dilihatnya |
| `forward` | model final | candle **setelah** data training berakhir | data benar-benar baru (paper trading) |
| `replay` | – (membaca CSV) | sama dengan `walkforward` | cepat, tanpa TensorFlow |

Mode `walkforward` mencocokkan prediksi model yang dimuat dengan prediksi saat
training dan mencetak selisihnya. Selisih ≈ 0 membuktikan model yang
disimulasikan sama persis dengan model yang dievaluasi.

Mode `forward` akan menolak berjalan bila belum ada cukup candle baru setelah
data training. Jalankan lagi setelah beberapa minggu untuk forward test yang
sesungguhnya.

```bash
python -m shared.registry                                   # daftar model tersimpan
python develop/deployment.py --model <nama_run>              # sinyal live dari model tertentu
```

Repo ini menyertakan satu model yang sudah dilatih di data BTC/USD asli
(lihat `models/LATEST`), jadi simulasi bisa langsung dijalankan tanpa training.
Model hasil training Anda sendiri tidak ikut ter-commit (diabaikan `.gitignore`).

### Timeframe

```bash
python model_building/train_model.py --timeframe 4H          # 1h | 4H | 1D | 1W | 1M
python model_building/train_model.py --timeframe 1D --years 8
python model_building/data_collection.py --timeframe 1W --years 8   # data saja
```

Setiap timeframe punya profil parameter sendiri (`PROFILES` di `shared/config.py`).
Semua parameter bisa ditimpa lewat CLI (`--lookback`, `--horizon`, `--n-folds`, ...).
Model yang tersimpan membawa timeframe-nya, jadi simulasi dan sinyal live otomatis
memakai timeframe yang sama.

| Timeframe | Input | Label (horizon) | Filter tren besar | Jaringan | Candle dalam 8 tahun |
|---|---|---|---|---|---|
| 1h | 48 candle (2 hari) | 24 candle (1 hari) | EMA 50 hari | penuh | 70.112 |
| 4H | 42 candle (7 hari) | 24 candle (4 hari) | EMA 50 hari | penuh | 17.528 |
| 1D | 30 candle (30 hari) | 24 candle (24 hari) | EMA 200 hari | lebih kecil | 2.920 |
| 1W | 16 candle (4 bulan) | 16 candle (4 bulan) | EMA 52 minggu | kecil | 416 |
| 1M | 6 candle (6 bulan) | 6 candle (6 bulan) | EMA 24 bulan | kecil | 95 |

Catatan desain:

* **Batas candle sama dengan Binance**: 4H mulai 00/04/08… UTC, 1D mulai 00:00 UTC,
  1W mulai Senin 00:00 UTC, 1M mulai tanggal 1. Candle pertama/terakhir yang
  terpotong dibuang.
* **Horizon dipilih per jumlah candle, bukan per lama waktu.** ATR diukur per
  candle, jadi peluang TP 3×ATR tersentuh ditentukan oleh jumlah candle. Di data
  BTC 8 tahun, sekitar 24 candle memberi label seimbang (HOLD 40–48%); horizon
  10 candle di 1D menghasilkan HOLD 70% dan model hampir tidak pernah memberi sinyal.
* Fitur dihitung per candle seperti indikator klasik (RSI 14, SMA 50, …); yang
  disesuaikan hanya jendela panjang (tren besar, rezim volatilitas) dan musiman
  (jam untuk 1h/4H, hari dan bulan untuk 1D, bulan untuk 1W/1M).

**Hasil uji di data BTC/USD asli** (walk-forward, model dimuat dari disk, satu run per timeframe):

| Timeframe | Periode out-of-sample | ROI | Sharpe | Max DD | Posisi | Buy & Hold |
|---|---|---|---|---|---|---|
| 1h (model di repo, data 6 tahun) | Mar 2025 – Des 2026 | +12,61% | 1,11 | −6,76% | 78 | −28,98% |
| 4H | Nov 2024 – Nov 2026 | −11,08% | −0,74 | −13,54% | 77 | −11,17% |
| 1D | Agu 2024 – Nov 2026 | +2,91% | 0,49 | −4,60% | 14 | +28,31% |
| 1W | Agu 2024 – Agu 2026 | tidak trading | – | – | 0 | – |
| 1M | – | ditolak: data tidak cukup | – | – | – | – |

Cara membacanya:

* **1h** adalah satu-satunya timeframe dengan hasil positif yang konsisten di
  beberapa run, walaupun variasinya besar (lihat bagian hasil di bawah).
* **4H** rugi kira-kira sebesar buy & hold, tetapi dengan drawdown jauh lebih
  kecil; hanya 1 dari 5 fold untung, sisi SELL paling merugi.
* **1D** hanya menghasilkan 14 transaksi dalam 2 tahun lebih — terlalu sedikit
  untuk menyimpulkan apa pun.
* **1W dan 1M tidak cocok untuk deep learning dengan 8 tahun data.** 1W hanya
  memberi ~180–220 candle per blok training, dan kalibrasi tidak menemukan edge
  sehingga agen memilih tidak trading. 1M hanya 95 candle; walk-forward butuh
  minimal ±127, jadi pipeline berhenti dengan penjelasan. Dengan `--years 14`
  (data Bitstamp sejak 2012) 1M bisa berjalan secara teknis, tetapi ~70 sampel
  training tidak berarti secara statistik.

### 3) Sinyal terkini & monitoring

```bash
python develop/deployment.py --last 5 --equity 2500   # sinyal + SL/TP + ukuran posisi untuk akun Anda
python develop/deployment.py --json --log             # JSON, dicatat ke logs/predictions.csv
python develop/monitoring.py --check                  # data drift (PSI) vs distribusi training
python develop/monitoring.py --performance            # hit rate sinyal live vs hasil sebenarnya
```

* Sinyal hanya memakai candle yang **sudah tutup**; candle yang sedang berjalan
  dibuang. Bila candle terakhir sudah lama (data basi), muncul peringatan.
* Bila model dilatih dari CSV atau data sintetis, sinyal live otomatis
  mengambil data pasar terbaru (`--source` untuk memilih sumbernya).
* `--performance` mengisi hasil sebenarnya (label triple-barrier) untuk setiap
  sinyal yang dicatat setelah horizon-nya lewat, lalu membandingkan hit rate
  dengan win rate impas (SL ÷ (SL + TP) = 40%). Jalankan `deployment.py --log`
  setiap jam (cron / Task Scheduler) agar lognya terisi.

### 4) Pengujian otomatis

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

20 tes untuk bagian yang, bila salah, membuat backtest menipu: fitur tidak
boleh mengintip masa depan, label triple-barrier dicocokkan dengan perhitungan
brute-force, matematika eksekusi (entry di open berikutnya, SL didahulukan,
gap, fee, ukuran posisi 1%), purge walk-forward, pembersihan data, dan PSI.
Tes ini sudah diverifikasi dengan *mutation testing*: tujuh bug yang sengaja
dimasukkan kembali semuanya tertangkap.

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

 EVALUASI AKHIR AGEN SIMULASI
 Sumber sinyal           : walk-forward out-of-sample
 ROI                     :         +18.42%   (setara +24.90%/tahun)
 Sharpe Ratio            :          1.412
 Maximum Drawdown        :         -11.80%
```

(Angka di atas hanya ilustrasi format keluaran, bukan hasil yang dijanjikan.)

---

## Parameter penting

**Training** (`model_building/train_model.py`)

| Parameter | Default | Keterangan |
|---|---|---|
| `--timeframe` | `1h` | `1h`, `4H`, `1D`, `1W`, `1M` — memilih profil parameter |
| `--years` | 8 | Jumlah tahun data terakhir (`--days` untuk angka hari persis) |
| `--arch` | `cnn_bigru` | Arsitektur: `cnn_bigru`, `lstm`, atau `mlp` |
| `--lookback` | profil | Jumlah candle per sampel input (lihat tabel timeframe) |
| `--label-mode` | `triple_barrier` | `triple_barrier` atau `fixed_horizon` (cara lama) |
| `--horizon` | profil | Batas waktu triple-barrier = batas lama posisi |
| `--stop-loss-atr` / `--take-profit-atr` | 2.0 / 3.0 | Barrier label **dan** SL/TP eksekusi (R:R 1,5) |
| `--ensemble` | 3 | Jumlah model per ensemble |
| `--validation` | `walkforward` | `walkforward` (disarankan) atau `holdout` |
| `--n-folds` | 5 | Jumlah fold walk-forward |
| `--wf-scheme` | `expanding` | `expanding` (anchored) atau `rolling` (sliding) |
| `--epochs` / `--patience` | 60 / 6 | Batas epoch & early stopping |

**Simulasi** (`develop/simulate_trading.py`)

| Parameter | Default | Keterangan |
|---|---|---|
| `--mode` | `walkforward` | `walkforward` (model fold), `forward` (model final, data baru), `replay` |
| `--model` | `models/LATEST` | Nama run model tersimpan yang dipakai |
| `--sizing` | `risk` | `risk` = rugi saat SL tetap; `fixed` = notional tetap |
| `--risk-pct` | 0.01 | Risiko per posisi (1% ekuitas) |
| `--threshold` | hasil kalibrasi | Paksa satu threshold untuk semua fold |
| `--min-edge` | 0.05 | p(arah) harus melebihi p(arah lawan) sebanyak ini |
| `--breakeven-r` | 0 (off) | Pindah SL ke entry setelah +nR |
| `--trail-atr` | 0 (off) | Trailing stop n×ATR setelah breakeven |
| `--cooldown` | 6 | Jeda candle setelah kena stop loss |
| `--no-trend-filter` | – | Matikan filter tren besar (EMA lambat profil timeframe) |
| `--no-short` | – | Hanya posisi BUY |

Mengubah parameter simulasi lalu memilih yang hasil backtest-nya paling bagus
adalah bentuk overfitting ke data test. Tetapkan parameter dari prinsip
manajemen risiko, bukan dari hasil backtest.

---

## Hasil pengujian di data BTC asli

Data: BTC/USD per jam dari Bitstamp, Jan 2021 → Des 2026 (51.883 candle).
Walk-forward 4 fold; periode out-of-sample **2 Mar 2025 → 1 Des 2026**, saat
BTC turun dari ~94rb ke ~59rb. Modal 10.000 USDT, fee 0,04% + slippage 0,02%
per sisi. Semua angka di bawah berasal dari prediksi yang tidak pernah dilihat
model saat training.

| | Versi lama | Run 1 | Run 2 | **Run 3 = model di repo** |
|---|---|---|---|---|
| ROI | −10,81% | +3,79% | +19,48% | **+12,61%** |
| Sharpe Ratio | −1,12 | +0,35 | +1,23 | **+1,11** |
| Maximum Drawdown | −14,20% | −7,71% | −6,59% | **−6,76%** |
| Jumlah posisi | 230 | 93 | 129 | 78 |
| Profit factor | 0,80 | 1,09 | 1,33 | 1,40 |
| SQN | – | −0,08 | 1,27 | 1,04 |
| Fold untung | – | 2 dari 4 | 4 dari 4 | 4 dari 4 |
| Buy & Hold di periode sama | −29,70% | −29,70% | −29,40% | −28,98% |

Run 1 dan 2 memakai file CSV lokal; run 3 dilatih dengan `--source bitstamp`
dan disimpan di `models/` sehingga bisa disimulasikan ulang di komputer mana
pun. Hasil run 3 di atas dihasilkan oleh **model yang dimuat dari disk**:
prediksi ke-15.339 candle cocok dengan prediksi saat training (selisih maks
1,1×10⁻¹⁶). Per fold (strategi vs buy & hold): +5,55% vs +37,60% ·
+5,48% vs −18,51% · +0,37% vs −36,26% · +0,78% vs −0,74%.

![ROI per fold](docs/img/walkforward_folds_btc_2025_2026.png)
![Kurva ekuitas](docs/img/equity_curve_btc_2025_2026.png)

**Cara membaca hasil ini dengan jujur:**

* **Variasi antar-run lebih besar daripada edge-nya.** Ketiga run memakai data
  dan metode yang praktis sama, tetapi ROI-nya +3,8%, +19,5%, dan +12,6%. Satu angka backtest tidak bisa dipercaya
  sendirian. Sebelum mempercayai model, jalankan beberapa seed dan lihat
  sebarannya:
  `for s in 1 2 3 4 5; do python model_building/train_model.py --source bitstamp --years 6 --n-folds 4 --seed $s && python develop/simulate_trading.py | grep "ROI  "; done`
* Yang **konsisten** di ketiga run: hasil positif, drawdown kecil (−6,6% s.d.
  −7,7%) saat BTC jatuh −55,8% dari puncaknya, agen hanya di pasar 4–8% waktu,
  dan jauh lebih baik daripada versi lama.
* Model lama terlihat lebih "akurat" (balanced accuracy 0,41) tetapi edge
  arahnya nol: ia pintar menebak kapan pasar *diam*, bukan *ke mana* pasar
  bergerak. Akurasi klasifikasi bukan ukuran profitabilitas.
* Manajemen risiko saja (diuji di atas prediksi model lama) mengubah −12,5%
  menjadi ~0% dengan drawdown −6,8%. Ia menyelamatkan modal, tetapi tidak
  menciptakan edge — edge harus datang dari model.
* Ini belum layak untuk modal sungguhan. Perlakukan sebagai titik awal riset.

Simulasikan ulang model run 3 yang ada di repo (tanpa training, beberapa menit):

```bash
python develop/simulate_trading.py          # memuat models/LATEST
```

Latih model baru dengan pengaturan yang sama (~35 menit di 2 CPU):

```bash
python model_building/train_model.py --source bitstamp --days 2162 --n-folds 4
python develop/simulate_trading.py
```

**Langkah riset berikutnya yang disarankan:** filter biaya-terhadap-risiko
(lewati setup bila fee + slippage > ~15% dari jarak stop loss — di pasar tenang
biaya bisa memakan seperempat R), data tambahan seperti funding rate dan open
interest futures, dan forward test (paper trading) minimal 3 bulan.

---

## Catatan metodologi (yang membuat backtest ini jujur)

* **Tanpa look-ahead bias** — sinyal dihitung pada harga penutupan bar *i*,
  order dieksekusi pada harga pembukaan bar *i+1*.
* **Tanpa kebocoran data** — pengujian memakai Walk-Forward Validation, bukan
  pembagian acak: scaler dan bobot model dilatih ulang di tiap fold hanya
  dengan data sebelum blok uji, dengan *purge gap* sebesar horizon label di
  antara blok sehingga label sampel train tidak pernah dihitung dari candle
  yang masuk blok uji.
* **ATR saat keputusan** — jarak SL/TP memakai ATR candle sinyal (sudah
  diketahui saat close), bukan ATR candle entry yang belum selesai.
* **Threshold tanpa ngintip** — threshold probabilitas dipilih di blok validasi
  tiap fold, tidak pernah di blok test.
* **Gap realistis** — bila harga membuka melewati stop, eksekusi di harga open.
* **Satu baris = satu candle tutup** — candle yang sedang berjalan dibuang,
  candle yang hilang diisi candle datar, candle volume 0 tetap dipakai. Dengan
  begitu `lookback`, horizon label, dan `max_hold` selalu sama dengan waktu nyata.
* **Conv1D causal** — konvolusi memakai padding `causal`, jadi tiap posisi
  waktu hanya melihat candle sebelumnya. Arah mundur pada BiGRU tetap sah
  karena hanya membaca ulang candle di dalam window yang seluruhnya berada
  di masa lalu relatif terhadap titik keputusan.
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
