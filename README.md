# deepBTC_learning — Pipeline Deep Learning & Simulasi Trading BTC

Pipeline lengkap untuk membangun model **CNN-BiGRU** prediksi arah harga Bitcoin
pada **candle 1 jam** (default 8 tahun data terakhir),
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
| **Label triple-barrier** | Label = apakah TP (3×ATR) tersentuh sebelum SL (2×ATR) dalam 24 jam, dengan entry di open candle berikutnya | Model belajar persis hal yang menentukan untung-rugi agen, bukan sekadar "naik/turun 0,4% dalam 6 jam" |
| **Anatomi candle** | Body, upper/lower wick, range, close-location, gap — dinormalisasi ATR | Bahan baku Conv1D untuk membaca pola candlestick; pola di harga 20k dan 100k jadi sebanding |
| **Konteks timeframe tinggi** | Jarak ke EMA 20/50 hari, kemiringannya, RSI harian, posisi dalam range 20 hari | Setup di 1 jam bermakna beda saat tren harian naik vs turun |
| **Rezim volatilitas** | ADX, persentil ATR 30 hari, return ternormalisasi volatilitas | Model tahu sedang di pasar tenang atau liar |
| **Ensemble seed** | Rata-rata K model dengan inisialisasi berbeda | Meredam varians — dua training CNN-BiGRU bisa memberi sinyal cukup berbeda |
| **Kalibrasi threshold per fold** | Threshold dipilih di blok validasi berdasarkan SQN; fold tanpa edge → tidak trading | Tidak ada threshold hasil "ngintip" data test; tidak ada edge, tidak masuk pasar |
| **Sizing berbasis risiko** | Ukuran posisi dihitung agar SL = 1% ekuitas | Volatilitas tinggi → posisi kecil; satu loss tidak pernah menghancurkan akun |
| **SL/TP tetap = definisi label** | Eksekusi memakai SL 2×ATR dan TP 3×ATR yang sama dengan label; breakeven/trailing tersedia tetapi nonaktif | Model memprediksi persis hal yang dialami agen. Breakeven di 1R dengan TP di 1,5R memotong banyak posisi yang seharusnya kena TP |
| **Cooldown** | Jeda 6 candle setelah stop loss | Mencegah "revenge trading" di pasar sideways |
| **Filter tren** | BUY hanya di atas EMA 50 hari, SELL hanya di bawah | "Trade with the trend" |
| **Satu aturan keputusan** | Simulator, kalibrasi, dan sinyal live memakai fungsi `decide()` yang sama | Yang di-backtest = yang dijalankan di live |

## Struktur folder

Proyek dipisah menjadi dua folder kerja + satu folder modul bersama:

```
deepBTC_learning/
├── model_building/        # TAHAP 1-4 : membuat model
│   ├── data_collection.py     1. Pengumpulan data OHLCV (Binance / Yahoo)
│   ├── features.py            2. Pra-pemrosesan & feature engineering
│   ├── model_dnn.py           3. 9 arsitektur DL (utama: CNN-BiGRU)
│   ├── walk_forward.py        4. Walk-Forward Validation (fold antiwaktu)
│   ├── train_model.py            Orkestrator training + evaluasi model
│   └── compare_models.py         Perbandingan arsitektur dengan kondisi identik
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
| 3. Deep Neural Network | `model_building/model_dnn.py` | **CNN-BiGRU** (ensemble K seed): Conv1D(64) → Conv1D(128) → BiGRU(96) → BiGRU(48) → Dense(64) → softmax 3 kelas, dengan BatchNorm + Dropout + L2. 8 arsitektur lain untuk perbandingan: `mlp`, `cnn`, `lstm`, `gru`, `bilstm`, `cnn_lstm`, `tcn`, `transformer`; fallback scikit-learn MLP bila TensorFlow tidak ada |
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
# CNN-BiGRU + walk-forward 5 fold, candle 1 jam, 8 tahun data terakhir (default)
python model_building/train_model.py

# ubah panjang histori
python model_building/train_model.py --years 6

# skema rolling (panjang blok train tetap) dengan 8 fold
python model_building/train_model.py --wf-scheme rolling --n-folds 8

# arsitektur lain (lihat tabel di bawah), atau validasi holdout tunggal (cara lama)
python model_building/train_model.py --arch tcn
python model_building/train_model.py --arch mlp --validation holdout

# bila API bursa diblokir: data BTC/USD asli Bitstamp yang di-hosting di GitHub
python model_building/train_model.py --source bitstamp --days 2162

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

### Bandingkan arsitektur deep learning

`compare_models.py` melatih beberapa arsitektur dengan kondisi yang **identik**
lalu menyusun tabel dan grafik perbandingan. Yang sama untuk semua: candle yang
persis sama, 50 fitur, label triple-barrier, fold walk-forward, seed, jumlah
epoch, kalibrasi threshold, dan mesin backtest (fee, slippage, stop loss, ukuran
posisi). Satu-satunya yang berbeda adalah jaringan saraf yang membaca window
48 candle × 50 fitur.

| `--arch` | Cara membaca window 48 candle | Parameter |
|---|---|---:|
| `mlp` | DNN fully-connected; window diratakan jadi satu vektor (tanpa urutan waktu) | 667.395 |
| `cnn` | Conv1D: pola candlestick lokal (3 candle), lalu global average pooling | 93.579 |
| `lstm` | LSTM 2 lapis: memori jangka panjang, membaca kiri → kanan | 84.435 |
| `gru` | GRU 2 lapis: seperti LSTM, gerbang lebih sedikit | 67.179 |
| `bilstm` | LSTM dua arah 2 lapis | 104.651 |
| `cnn_lstm` | Conv1D meringkas pola lokal, LSTM membaca urutannya | 152.907 |
| `cnn_bigru` | **model utama**: Conv1D, lalu GRU dua arah | 241.611 |
| `tcn` | Temporal Convolutional Network: konvolusi kausal ber-dilasi 1/2/4/8 + residual; jangkauan pandang 61 candle ≥ window 48 | 108.683 |
| `transformer` | Transformer encoder: self-attention 4 head antar candle + positional embedding | 77.835 |

```bash
# semua 9 arsitektur (ensemble 1 per arsitektur agar waktu wajar)
python model_building/compare_models.py --source bitstamp --tag uji1

# bertahap: tag yang sama menggabungkan hasil, data dikunci ke snapshot pertama
python model_building/compare_models.py --tag uji1 --archs mlp cnn lstm gru
python model_building/compare_models.py --tag uji1 --archs bilstm cnn_lstm cnn_bigru tcn transformer

# ulangi dengan seed lain, lalu gabungkan (rata-rata, min, maks per arsitektur)
python model_building/compare_models.py --source bitstamp --tag uji1_seed7 --seed 7 --data-from uji1
python model_building/compare_models.py --aggregate uji1 uji1_seed7 --tag uji1_gabungan

# buat ulang tabel & grafik saja
python model_building/compare_models.py --tag uji1 --summary-only
```

Satu run per arsitektur **tidak cukup** untuk memeringkat: hasil satu arsitektur
bisa berubah dari untung ke rugi hanya karena seed berbeda. `--aggregate`
menggabungkan beberapa tag yang identik kecuali seed-nya (tag yang berbeda
data atau pengaturannya ditolak), mengurutkan menurut Sharpe rata-rata, lalu
menjalankan **uji permutasi**: apakah arsitektur teratas memang lebih baik,
atau hanya terlihat unggul karena dipilih dari banyak kandidat?

Keluaran → `reports/compare/<tag>/`: `perbandingan.md` / `.csv` (ROI, ROI per
tahun, Sharpe, Max DD, jumlah posisi, profit factor, SQN, fold untung, balanced
accuracy, AUC, edge sinyal, waktu training), `perbandingan_roi_sharpe.png`, dan
`perbandingan_ekuitas.png`. Tag yang sudah ada menolak pengaturan yang berbeda
(seed, epoch, fold, …) supaya perbandingannya tetap adil.

Setiap arsitektur juga disimpan sebagai run di `models/` (tanpa mengubah
`models/LATEST`), jadi bisa disimulasikan dengan
`python develop/simulate_trading.py --model <run>`. Secara default hanya model
fold yang dilatih (cukup untuk mode `walkforward` dan `replay`); tambahkan
`--with-final` bila ingin model final untuk sinyal live.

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

Repo ini menyertakan dua model 1 jam yang sudah dilatih di data BTC/USD asli,
jadi simulasi bisa langsung dijalankan tanpa training: model 8 tahun
(`models/LATEST`, dipakai otomatis) dan model ≈6 tahun sebagai pembanding
(pilih dengan `--model`). Lihat [hasil pengujian](#hasil-pengujian-di-data-btc-asli).
Model hasil training Anda sendiri tidak ikut ter-commit (diabaikan `.gitignore`).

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
  sinyal yang dicatat setelah 24 jamnya lewat, lalu membandingkan hit rate
  dengan win rate impas (SL ÷ (SL + TP) = 40%). Jalankan `deployment.py --log`
  setiap jam (cron / Task Scheduler) agar lognya terisi.

### 4) Pengujian otomatis

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

40 tes, terutama untuk bagian yang, bila salah, membuat backtest menipu: fitur
tidak boleh mengintip masa depan, label triple-barrier dicocokkan dengan
perhitungan brute-force, matematika eksekusi (entry di open berikutnya, SL
didahulukan, gap, fee, ukuran posisi 1%), purge walk-forward, pembersihan data,
dan PSI. Ditambah uji bahwa kesembilan arsitektur bisa dilatih, disimpan, dan
dimuat ulang dengan prediksi identik (dilewati bila TensorFlow tidak ada).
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
| `--years` | 8 | Jumlah tahun data 1 jam terakhir (`--days` untuk angka hari persis) |
| `--arch` | `cnn_bigru` | Arsitektur: `cnn_bigru`, `lstm`, atau `mlp` |
| `--lookback` | 48 | Jumlah candle per sampel input (2 hari pada 1h) |
| `--label-mode` | `triple_barrier` | `triple_barrier` atau `fixed_horizon` (cara lama) |
| `--horizon` | 24 | Batas waktu triple-barrier = batas lama posisi |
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
| `--no-trend-filter` | – | Matikan filter tren EMA 50 hari |
| `--no-short` | – | Hanya posisi BUY |

Mengubah parameter simulasi lalu memilih yang hasil backtest-nya paling bagus
adalah bentuk overfitting ke data test. Tetapkan parameter dari prinsip
manajemen risiko, bukan dari hasil backtest.

---

## Hasil pengujian di data BTC asli

Repo ini berisi dua model 1 jam yang dilatih di data BTC/USD asli (Bitstamp).
Keduanya dimuat dari disk saat simulasi, dan prediksinya dicocokkan dengan
prediksi saat training (selisih maks < 10⁻¹⁶).

| Model | Data training | Walk-forward | Status |
|---|---|---|---|
| `20261203_110702_BTCUSDT_1h_cnn_bigru` | 8 tahun (Des 2018 – Des 2026, 70.110 candle) | 5 fold | **LATEST** (dipakai otomatis) |
| `20261203_083859_BTCUSDT_1h_cnn_bigru` | ≈6 tahun (Jan 2021 – Des 2026, 51.874 candle) | 4 fold | disimpan sebagai pembanding |

Modal 10.000 USDT, risiko 1% per posisi, fee 0,04% + slippage 0,02% per sisi.
Semua angka berasal dari prediksi yang tidak pernah dilihat model saat training.

### Model 8 tahun (LATEST) — out-of-sample Jul 2024 → Des 2026

| ROI | Sharpe | Max DD | Posisi | Profit factor | SQN | Fold untung | Buy & Hold |
|---|---|---|---|---|---|---|---|
| +3,07% (+1,28%/tahun) | 0,18 | −12,82% | 217 | 1,03 | 0,06 | 2 dari 5 | −6,69% (MDD −55,84%) |

Per fold (strategi vs buy & hold): Jul 2024–Jan 2025 −3,78% vs +57,42% ·
Jan–Jun 2025 tidak trading (tanpa edge di validasi) vs +6,31% ·
Jun–Des 2025 +7,69% vs −19,14% · Des 2025–Jun 2026 +0,02% vs −28,67% ·
Jun–Des 2026 −0,56% vs −3,55%. Fee total 1.524 USDT memakan hampir seluruh
untung kotor.

![ROI per fold](docs/img/walkforward_folds_1h_8tahun.png)
![Kurva ekuitas](docs/img/equity_curve_1h_8tahun.png)

### Perbandingan di periode yang sama — Mar 2025 → Des 2026

| | Versi lama | Run 1 | Run 2 | Model 6 tahun | **Model 8 tahun** |
|---|---|---|---|---|---|
| ROI | −10,81% | +3,79% | +19,48% | +12,61% | **+7,12%** |
| Sharpe Ratio | −1,12 | +0,35 | +1,23 | +1,11 | **+0,52** |
| Maximum Drawdown | −14,20% | −7,71% | −6,59% | −6,76% | **−11,56%** |
| Jumlah posisi | 230 | 93 | 129 | 78 | 127 |
| Profit factor | 0,80 | 1,09 | 1,33 | 1,40 | 1,12 |
| SQN | – | −0,08 | 1,27 | 1,04 | 0,29 |
| Buy & Hold | −29,70% | −29,70% | −29,40% | −28,98% | −28,98% |

Run 1 dan 2 memakai data 6 tahun dari file CSV lokal dan tidak disimpan.

**Cara membaca hasil ini dengan jujur:**

* **Variasi antar-run lebih besar daripada edge-nya.** Empat run dengan metode
  yang sama memberi ROI +3,8% sampai +19,5% di periode yang sama. Satu angka
  backtest tidak bisa dipercaya sendirian.
* **Data 8 tahun tidak terbukti lebih baik.** Model 8 tahun lebih lemah daripada
  model 6 tahun di periode yang sama, tetapi selisihnya masih di dalam rentang
  variasi antar-run. Data 2018–2020 berasal dari rezim pasar yang berbeda.
* **Yang konsisten:** semua versi baru positif saat BTC turun, dengan drawdown
  jauh di bawah buy & hold. Saat pasar naik kuat (Jul 2024 – Jan 2025), agen
  tertinggal jauh dari buy & hold.
* Model lama terlihat lebih "akurat" (balanced accuracy 0,41) tetapi edge
  arahnya nol: ia pintar menebak kapan pasar *diam*, bukan *ke mana* pasar
  bergerak. Akurasi klasifikasi bukan ukuran profitabilitas.
* Manajemen risiko saja (diuji di atas prediksi model lama) mengubah −12,5%
  menjadi ~0% dengan drawdown −6,8%. Ia menyelamatkan modal, tetapi tidak
  menciptakan edge — edge harus datang dari model.
* Ini belum layak untuk modal sungguhan. Perlakukan sebagai titik awal riset.

Simulasikan model di repo (tanpa training, beberapa menit):

```bash
python develop/simulate_trading.py                                              # model 8 tahun (LATEST)
python develop/simulate_trading.py --model 20261203_083859_BTCUSDT_1h_cnn_bigru  # model 6 tahun
python develop/simulate_trading.py --start 2025-03-02 --end 2026-12-01          # periode tertentu
```

Latih ulang dengan pengaturan yang sama (~50 menit di 2 CPU), atau ukur
sebaran hasil dengan beberapa seed:

```bash
python model_building/train_model.py --source bitstamp
for s in 1 2 3 4 5; do python model_building/train_model.py --source bitstamp --seed $s && python develop/simulate_trading.py | grep "ROI  "; done
```

### Perbandingan 9 arsitektur deep learning — 3 seed

Sembilan arsitektur dilatih dengan `compare_models.py` dalam kondisi identik:
70.098 candle 1 jam yang persis sama (Des 2018 – Des 2026, snapshot dikunci),
50 fitur, label triple-barrier, walk-forward 5 fold, early stopping, kalibrasi
threshold, dan backtest yang sama. Tiap arsitektur dilatih dengan 3 seed
(42, 7, 123) → 27 run, ±7 jam di 2 CPU. Satu model per fold (ensemble 1),
sedangkan model LATEST memakai ensemble 3, jadi angkanya tidak bisa
dibandingkan langsung dengan tabel di atas. Out-of-sample Jul 2024 → Des 2026,
buy & hold −6,36%. Diurutkan menurut Sharpe rata-rata.

| Arsitektur | ROI seed 7 | ROI seed 42 | ROI seed 123 | ROI rata-rata | Seed untung | Sharpe rata-rata | Max DD rata-rata | AUC | Parameter | Menit/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer | +16,98% | +4,38% | +6,69% | **+9,35%** | 3/3 | 0,44 | −12,26% | 0,617 | 77.835 | 18 |
| LSTM | −7,23% | +12,23% | +7,75% | **+4,25%** | 2/3 | 0,26 | −15,56% | 0,617 | 84.435 | 11 |
| GRU | +7,53% | −9,75% | +18,12% | **+5,30%** | 2/3 | 0,23 | −16,90% | 0,628 | 67.179 | 14 |
| BiLSTM | +4,41% | +1,48% | −1,43% | **+1,49%** | 2/3 | 0,11 | −15,08% | 0,620 | 104.651 | 13 |
| MLP | −7,31% | −5,04% | +26,29% | **+4,65%** | 1/3 | 0,10 | −13,08% | 0,621 | 667.395 | 3 |
| CNN-LSTM | −5,86% | +6,08% | −0,68% | **−0,15%** | 1/3 | 0,02 | −11,85% | 0,616 | 152.907 | 8 |
| TCN | −1,86% | −1,09% | −2,40% | **−1,78%** | 0/3 | −0,08 | −11,13% | 0,624 | 108.683 | 49 |
| CNN | +10,18% | −2,74% | −17,14% | **−3,23%** | 1/3 | −0,18 | −15,10% | 0,609 | 93.579 | 5 |
| CNN-BiGRU | −7,09% | −7,79% | +3,07% | **−3,94%** | 1/3 | −0,19 | −13,43% | 0,622 | 241.611 | 14 |

![ROI dan Sharpe per seed untuk 9 arsitektur](docs/img/perbandingan_arsitektur_3seed.png)

Titik abu-abu = satu seed, garis biru = rata-rata. Hasil lengkap tiap seed
(tabel, JSON per arsitektur, grafik) ada di `docs/compare/`.

**Cara membaca hasil ini dengan jujur:**

* **Tidak ada pemenang yang terbukti.** Uji permutasi: bila ke-27 run itu
  dibagi ulang secara acak ke 9 "arsitektur palsu", arsitektur "terbaik" hasil
  pembagian acak itu rata-rata ROI-nya +10,4% — lebih tinggi daripada
  Transformer (+9,35%). p = 0,46 untuk Sharpe dan 0,65 untuk ROI. Peluang
  minimal satu arsitektur untung di ketiga seed hanya karena kebetulan: 68%.
* **Seed lebih menentukan daripada arsitektur.** Simpangan baku ROI di dalam
  satu arsitektur (8,8 poin) dua kali simpangan antar arsitektur (4,5 poin).
  MLP: −7,31% / −5,04% / +26,29%. LSTM juara di seed 42 (+12,23%) tetapi rugi
  di seed 7 (−7,23%).
* **Kemampuan prediksinya praktis sama.** AUC semua arsitektur 0,609–0,628, dan
  korelasi AUC dengan ROI di 27 run hanya 0,13. MLP dengan 667 ribu parameter
  tidak lebih baik daripada GRU dengan 67 ribu.
* **Semua cepat overfit.** Dengan early stopping yang sama, val loss terbaik
  dicapai di epoch 1–2 untuk CNN, LSTM, BiLSTM, dan Transformer (LSTM dan
  BiLSTM selalu di epoch 1), epoch 1–5 untuk CNN-LSTM, GRU, dan CNN-BiGRU, dan
  epoch 3–9 untuk MLP. Hanya TCN yang terus membaik sampai epoch 9–17, sehingga
  3–4× lebih lama dilatih. Sinyal di data ini tipis: jaringan segera mulai
  menghafal noise.
* **Yang cukup konsisten:** TCN selalu rugi kecil (−1,1% s.d. −2,4%) dengan
  drawdown rata-rata terkecil, dan Transformer selalu untung (+4,4% s.d.
  +17,0%). Dengan hanya 3 seed, pola seperti ini masih bisa kebetulan (lihat
  poin pertama).
* **CNN-BiGRU tetap model utama.** Dengan ensemble 1 hasilnya lemah (2 dari 3
  seed rugi), tetapi model LATEST memakai ensemble 3 (+3,07% di periode yang
  hampir sama). Ensemble merata-ratakan beberapa seed sehingga variasinya
  lebih kecil. Mengganti arsitektur berdasarkan tabel ini sama saja dengan
  memilih seed yang beruntung.
* Rata-rata ke-27 run +1,77% (13 dari 27 untung) dengan drawdown rata-rata
  −13,8%, dibanding buy & hold −6,36%. Strateginya defensif, tetapi edge
  arsitektur mana pun belum terbukti.

Artinya **arsitektur bukan hambatan utama**. Edge yang nyata harus datang dari
informasi yang masuk ke model (fitur, data tambahan, definisi label), bukan
dari bentuk jaringannya.

Ulangi atau perluas, mis. dengan ensemble 3 dan lebih banyak seed:

```bash
python model_building/compare_models.py --source bitstamp --tag e3_s1 --ensemble 3 --seed 1
python model_building/compare_models.py --tag e3_s2 --ensemble 3 --seed 2 --data-from e3_s1
python model_building/compare_models.py --aggregate e3_s1 e3_s2 --tag e3_gabungan   # termasuk uji permutasi
```

Run perbandingan tidak ikut ter-commit (6–18 MB per run); hanya ringkasannya.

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
