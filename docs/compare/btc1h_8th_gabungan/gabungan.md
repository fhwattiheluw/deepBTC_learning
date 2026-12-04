# Perbandingan arsitektur — gabungan 3 seed (7, 42, 123)

Periode out-of-sample 2024-07-17 -> 2026-12-01 · ensemble 1 · buy & hold -6.36% · diurutkan menurut Sharpe rata-rata

| Arsitektur | Parameter | ROI rata-rata | ROI min … maks | Seed untung | Sharpe rata-rata | Sharpe min … maks | Max DD rata-rata | Posisi | Balanced acc | AUC | Edge sinyal | Menit/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| transformer | 77,835 | +9.35% | +4.38% … +16.98% | 3/3 | 0.44 | 0.21 … 0.65 | -12.26% | 230 | 0.4245 | 0.6165 | +0.278% | 18.4 |
| lstm | 84,435 | +4.25% | -7.23% … +12.23% | 2/3 | 0.26 | -0.24 … 0.70 | -15.56% | 222 | 0.4221 | 0.6171 | +0.226% | 11.2 |
| gru | 67,179 | +5.30% | -9.75% … +18.12% | 2/3 | 0.23 | -0.28 … 0.67 | -16.90% | 298 | 0.4329 | 0.6284 | +0.151% | 14.3 |
| bilstm | 104,651 | +1.49% | -1.43% … +4.41% | 2/3 | 0.11 | -0.00 … 0.21 | -15.08% | 249 | 0.4250 | 0.6203 | +0.184% | 13.4 |
| mlp | 667,395 | +4.65% | -7.31% … +26.29% | 1/3 | 0.10 | -0.45 … 0.91 | -13.08% | 219 | 0.4271 | 0.6212 | +0.231% | 2.8 |
| cnn_lstm | 152,907 | -0.15% | -5.86% … +6.08% | 1/3 | 0.02 | -0.25 … 0.30 | -11.85% | 189 | 0.4241 | 0.6159 | +0.315% | 8.3 |
| tcn | 108,683 | -1.78% | -2.40% … -1.09% | 0/3 | -0.08 | -0.13 … 0.00 | -11.13% | 121 | 0.4258 | 0.6238 | +0.151% | 49.4 |
| cnn | 93,579 | -3.23% | -17.14% … +10.18% | 1/3 | -0.18 | -0.94 … 0.51 | -15.10% | 152 | 0.4074 | 0.6088 | +0.177% | 5.3 |
| cnn_bigru | 241,611 | -3.94% | -7.79% … +3.07% | 1/3 | -0.19 | -0.44 … 0.18 | -13.43% | 166 | 0.4308 | 0.6219 | +0.295% | 13.8 |

## Apakah selisihnya nyata atau kebetulan?

Uji permutasi (20,000 kali acak ulang label arsitektur pada 27 run):

* Sharpe rata-rata terbaik 0.44 (transformer) — p = 0.461
* ROI rata-rata terbaik +9.35% — p = 0.647 (median 'terbaik' dari pengelompokan acak: +10.43%)
* simpangan baku ROI di dalam arsitektur 8.78 vs antar arsitektur 4.45

p ≥ 0,05: peringkat di atas **tidak bisa dibedakan dari keberuntungan seed**. Tambah seed sebelum memilih arsitektur.
