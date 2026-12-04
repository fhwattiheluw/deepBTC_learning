"""
===============================================================================
 SIMULASI TRADING BTC (BACKTEST) DENGAN MODEL DEEP LEARNING
===============================================================================
Alur singkat input -> output
----------------------------
  1. INPUT   : matriks fitur (OHLCV + RSI + MACD + ATR + ...) selama N candle
               terakhir  ->  bentuk (lookback, n_fitur).
  2. MODEL   : Conv1D membaca pola candlestick lokal -> BiGRU menganalisis
               tren dua arah -> Dense mengeluarkan probabilitas sinyal
               [SELL, HOLD, BUY].
  3. EKSEKUSI: agen simulasi membuka/menutup posisi sesuai sinyal + aturan
               risiko, lalu mencatat hasil akhir ke ROI, Sharpe Ratio, dan
               Maximum Drawdown.

Simulasi MEMUAT MODEL TERSIMPAN dari models/<run>/ (default models/LATEST):

  --mode walkforward  (default) memuat model setiap fold dari folds/fold_k/ dan
                      memprediksi periode test fold itu — periode yang tidak
                      pernah dilihat model tersebut. Hasilnya dicocokkan dengan
                      prediksi saat training sebagai bukti model yang sama.
  --mode forward      memuat model final dari final/ dan menyimulasikan candle
                      SETELAH data training berakhir (forward test / paper
                      trading pada data baru).
  --mode replay       membaca prediksi yang dibuat saat training (cepat, tanpa
                      memuat model).

Laporan yang dihasilkan:

    * PROFIT dan LOSS  (total, rata-rata, terbesar, per posisi)
    * POSISI BUY (long) dan POSISI SELL (short): jumlah, win rate, PnL
    * STOP LOSS: berapa kali tersentuh dan total kerugiannya
    * TAKE PROFIT, SIGNAL FLIP, TIMEOUT sebagai alasan keluar lainnya
    * ROI, Sharpe Ratio, Maximum Drawdown (evaluasi akhir agen)
    * Ekuitas akhir, profit factor, expectancy, Sortino
    * Perbandingan terhadap strategi Buy & Hold

Asumsi eksekusi (dibuat realistis, bukan optimistis)
----------------------------------------------------
    * Sinyal dihitung pada HARGA PENUTUPAN bar ke-i, order dieksekusi pada
      HARGA PEMBUKAAN bar ke-(i+1)  -> tidak ada look-ahead bias.
    * Stop loss / take profit diperiksa terhadap high & low intrabar.
      Bila keduanya tersentuh pada bar yang sama, STOP LOSS dianggap kena
      lebih dulu (asumsi konservatif / worst case).
    * Setiap sisi transaksi dikenakan fee + slippage.
    * Hanya satu posisi terbuka pada satu waktu (tanpa piramida, tanpa leverage).
    * Secara default simulasi berjalan di periode TEST (out-of-sample) —
      data yang tidak pernah dilihat model saat training.

Pemakaian
---------
    python develop/simulate_trading.py                          # model fold, historis
    python develop/simulate_trading.py --mode forward           # model final, data baru
    python develop/simulate_trading.py --model <nama_run>       # pilih model tersimpan
    python develop/simulate_trading.py --start 2025-06-01 --end 2025-12-31
    python develop/simulate_trading.py --capital 5000 --risk-pct 0.005
    python develop/simulate_trading.py --no-short               # hanya posisi BUY
    python -m shared.registry                                   # daftar model tersimpan
===============================================================================
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
from pathlib import Path

import pandas as pd

from shared import viz
from shared.backtest import Backtester, EXIT_REASONS, compute_stats
from shared.config import REPORT_DIR, Config, dump_json
from model_building.data_collection import collect
from model_building.model_dnn import arch_label
from develop.deployment import (load_bundle, predict_folds, predict_frame,
                                require_final, verify_against_training)

# ======================================================================
# Laporan
# ======================================================================
def print_report(s: dict, cfg: Config) -> None:
    line = "=" * 72
    sub = "-" * 72
    print(f"\n{line}\n HASIL SIMULASI TRADING BTC — MODEL {arch_label(cfg.arch)}\n{line}")
    print(f" Periode   : {s['periode_mulai']}  ->  {s['periode_akhir']}")
    print(f" Jumlah bar: {s['jumlah_bar']} ({cfg.interval})")
    sizing = (f"risiko {cfg.risk_pct*100:.1f}% ekuitas/posisi" if cfg.sizing == "risk"
              else f"notional {cfg.risk_per_trade*100:.0f}% ekuitas/posisi")
    print(f" Risiko    : {sizing} | SL {cfg.stop_loss_atr}xATR | TP {cfg.take_profit_atr}xATR"
          f" | fee {cfg.fee_rate*100:.3f}% + slip {cfg.slippage*100:.3f}%")
    print(f" Manajemen : breakeven {cfg.breakeven_r}R | trailing "
          f"{cfg.trail_atr if cfg.trail_atr > 0 else 'off'}xATR | cooldown "
          f"{cfg.cooldown_bars} bar | filter tren {'ON' if cfg.trend_filter else 'OFF'}")

    if s.get("total_posisi", 0) == 0:
        print(f"\n {s.get('catatan', 'Tidak ada posisi.')}")
        print(" Artinya: di periode ini model tidak menemukan setup yang lolos "
              "threshold hasil kalibrasi — modal utuh, tidak dipaksa trading.")
        _print_final(s, line)
        return

    print(f"\n{sub}\n MODAL & HASIL AKHIR\n{sub}")
    print(f" Modal awal              : {s['modal_awal']:>14,.2f} USDT")
    print(f" Modal akhir             : {s['modal_akhir']:>14,.2f} USDT")
    print(f" NET PnL                 : {s['net_pnl']:>+14,.2f} USDT  ({s['return_pct']:+.2f}%)")
    print(f" Total fee               : {s['total_fee']:>14,.2f} USDT")
    print(f" Waktu di pasar          : {s['exposure_pct']:>13.1f}%")

    print(f"\n{sub}\n POSISI\n{sub}")
    print(f" Total posisi            : {s['total_posisi']:>14}")
    print(f" Posisi BUY  (long)      : {s['posisi_buy_long']:>14}   "
          f"win rate {s['buy_win_rate_pct']:.1f}%   PnL {s['buy_net_pnl']:+,.2f}")
    print(f" Posisi SELL (short)     : {s['posisi_sell_short']:>14}   "
          f"win rate {s['sell_win_rate_pct']:.1f}%   PnL {s['sell_net_pnl']:+,.2f}")
    print(f" Posisi profit / loss    : {s['posisi_profit']:>7} / {s['posisi_loss']:<6}"
          f"  win rate total {s['win_rate_pct']:.2f}%")
    print(f" Rata-rata lama posisi   : {s['rata_bar_per_posisi']:>14} bar")

    print(f"\n{sub}\n PROFIT & LOSS\n{sub}")
    print(f" TOTAL PROFIT (menang)   : {s['total_profit']:>+14,.2f} USDT")
    print(f" TOTAL LOSS   (kalah)    : {s['total_loss']:>+14,.2f} USDT")
    print(f" Profit factor           : {s['profit_factor']:>14}")
    print(f" Rata-rata profit/menang : {s['rata_profit_per_win']:>+14,.2f} USDT")
    print(f" Rata-rata loss/kalah    : {s['rata_loss_per_loss']:>+14,.2f} USDT")
    print(f" Profit terbesar         : {s['profit_terbesar']:>+14,.2f} USDT")
    print(f" Loss terbesar           : {s['loss_terbesar']:>+14,.2f} USDT")
    print(f" Expectancy per posisi   : {s['expectancy_per_posisi']:>+14,.2f} USDT "
          f"({s['expectancy_r']:+.3f}R)")
    print(f" SQN (System Quality No.): {s['sqn']:>14.3f}   "
          f"(<1.6 lemah, 1.6-2 rata-rata, 2-3 bagus, >3 sangat bagus)")

    print(f"\n{sub}\n STOP LOSS & ALASAN KELUAR\n{sub}")
    print(f" STOP LOSS tersentuh     : {s['stop_loss_kena']:>14}   "
          f"({s['stop_loss_pct_dari_posisi']:.1f}% dari semua posisi)")
    print(f" Kerugian dari stop loss : {s['stop_loss_total_kerugian']:>+14,.2f} USDT")
    print(f" TAKE PROFIT tersentuh   : {s['take_profit_kena']:>14}")
    for reason, n in s["alasan_keluar"].items():
        if n:
            print(f"   - {reason:<22}: {n:>12}")

    print(f"\n{sub}\n RISIKO & PEMBANDING\n{sub}")
    print(f" Sortino ratio           : {s['sortino_ratio']:>14}")
    print(f" Calmar ratio            : {s['calmar_ratio']:>14}")
    print(f" Return Buy & Hold       : {s['buy_hold_return_pct']:>+14.2f}%  "
          f"(max drawdown {s['buy_hold_max_drawdown_pct']:.2f}%)")
    print(f" Selisih vs Buy & Hold   : {s['outperformance_pct']:>+14.2f}%")
    _print_final(s, line)


def _print_final(s: dict, line: str) -> None:
    print(f"\n{line}\n EVALUASI AKHIR AGEN SIMULASI\n{line}")
    print(f" Sumber sinyal           : {s.get('sumber_sinyal', '-')}")
    print(f" ROI                     : {s['roi_pct']:>+14.2f}%   "
          f"(setara {s['roi_tahunan_pct']:+.2f}%/tahun)")
    print(f" Sharpe Ratio            : {s['sharpe_ratio']:>14.3f}")
    print(f" Maximum Drawdown        : {s['max_drawdown_pct']:>14.2f}%")
    print(line)


# ----------------------------------------------------------------- plot
def plot_equity(curve: pd.DataFrame, trades: pd.DataFrame, cfg: Config, path) -> None:
    fig, ax = viz.new_figure(12, 5.2)
    t = pd.to_datetime(curve["timestamp"])

    strat = curve["equity"] / cfg.initial_capital * 100 - 100
    bh = curve["price"] / curve["price"].iloc[0] * 100 - 100

    ax.plot(t, strat, color=viz.S1, linewidth=2, label=f"Strategi {arch_label(cfg.arch)}")
    ax.plot(t, bh, color=viz.S2, linewidth=2, label="Buy & Hold")
    ax.axhline(0, color=viz.NEUTRAL, linewidth=1)

    # label langsung pada ujung seri
    ax.annotate(f"Strategi {strat.iloc[-1]:+.1f}%", (t.iloc[-1], strat.iloc[-1]),
                xytext=(6, 0), textcoords="offset points", color=viz.TEXT,
                fontsize=9, va="center")
    ax.annotate(f"Buy & Hold {bh.iloc[-1]:+.1f}%", (t.iloc[-1], bh.iloc[-1]),
                xytext=(6, 0), textcoords="offset points", color=viz.TEXT,
                fontsize=9, va="center")

    viz.style_axes(ax, f"Kurva ekuitas — strategi {arch_label(cfg.arch)} vs Buy & Hold "
                   "(out-of-sample)",
                   "waktu", "return kumulatif (%)")
    ax.legend(frameon=False, fontsize=9, labelcolor=viz.TEXT_2, loc="upper left")
    viz.save(fig, path)


def plot_exit_reasons(trades: pd.DataFrame, path) -> None:
    if trades.empty:
        return
    agg = (trades.groupby("exit_reason")
           .agg(jumlah=("no", "count"), pnl=("net_pnl", "sum"))
           .reindex(EXIT_REASONS).dropna(subset=["jumlah"]))
    if agg.empty:
        return
    fig, ax = viz.new_figure(9, 4.4)
    colors = [viz.GOOD if v > 0 else viz.BAD for v in agg["pnl"]]
    bars = ax.barh(agg.index, agg["pnl"], color=colors, height=0.55)
    for rect, (reason, row) in zip(bars, agg.iterrows()):
        x = rect.get_width()
        ax.text(x + (1 if x >= 0 else -1) * agg["pnl"].abs().max() * 0.02,
                rect.get_y() + rect.get_height() / 2,
                f"{row['pnl']:+,.0f} USDT  ({int(row['jumlah'])} posisi)",
                va="center", ha="left" if x >= 0 else "right",
                fontsize=8.5, color=viz.TEXT)
    ax.axvline(0, color=viz.NEUTRAL, linewidth=1)
    ax.margins(x=0.25)
    viz.style_axes(ax, "PnL bersih menurut alasan keluar posisi",
                   "PnL (USDT)", "")
    viz.save(fig, path)


# ======================================================================
# Data untuk model tersimpan
# ======================================================================
def load_data_for_run(cfg: Config, manifest: dict, source: str | None,
                      no_cache: bool, live: bool) -> pd.DataFrame:
    """
    Ambil data yang cukup untuk model tersimpan: fitur butuh histori sejak awal
    data training (data_start), jadi periode unduhan diperpanjang bila perlu.
    Untuk forward test (live=True) sumber statis (CSV/sintetis) diganti data
    pasar terbaru, karena data baru tidak mungkin ada di file lama.
    """
    trained_src = cfg.source
    if source:
        cfg.source = source
    elif trained_src == "csv" and (live or not Path(cfg.csv_path).exists()):
        cfg.source = "auto"
    elif trained_src == "synthetic" and live:
        cfg.source = "auto"
    if cfg.source != trained_src:
        print(f"   data     : {cfg.source} (training memakai {trained_src})")
    # data sintetis dibangun ulang dari ujung akhirnya: memperpanjang periode
    # mengubah SEMUA harganya, jadi panjangnya harus sama persis dengan training
    if manifest.get("data_start") and cfg.source != "synthetic":
        need = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(manifest["data_start"])).days + 3
        cfg.history_days = max(cfg.history_days, need)
    return collect(cfg, use_cache=not no_cache)


# ======================================================================
# MAIN
# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Simulasi trading BTC dengan model deep learning tersimpan")
    ap.add_argument("--model", default=None,
                    help="nama run di models/ (default: models/LATEST)")
    ap.add_argument("--mode", default="walkforward",
                    choices=["walkforward", "forward", "replay"],
                    help="walkforward = muat model tiap fold, simulasikan periode "
                         "test-nya; forward = muat model final, simulasikan data "
                         "SETELAH training; replay = baca prediksi saat training (cepat)")
    ap.add_argument("--source", default=None,
                    choices=["auto", "binance", "yahoo", "bitstamp", "synthetic"],
                    help="sumber data (default: sumber saat training)")
    ap.add_argument("--start", default="", help="tanggal mulai, mis. 2025-01-01")
    ap.add_argument("--end", default="", help="tanggal akhir")
    ap.add_argument("--capital", type=float, default=None)
    ap.add_argument("--sizing", default=None, choices=["risk", "fixed"],
                    help="risk = rugi tetap %% ekuitas per SL; fixed = notional %% ekuitas")
    ap.add_argument("--risk-pct", type=float, default=None,
                    help="risiko per posisi untuk sizing=risk (0.01 = 1%%)")
    ap.add_argument("--risk", type=float, default=None,
                    help="porsi notional per posisi untuk sizing=fixed")
    ap.add_argument("--threshold", type=float, default=None,
                    help="paksa threshold tunggal (abaikan hasil kalibrasi per fold)")
    ap.add_argument("--min-edge", type=float, default=None)
    ap.add_argument("--breakeven-r", type=float, default=None, help="0 = nonaktif")
    ap.add_argument("--trail-atr", type=float, default=None, help="0 = nonaktif")
    ap.add_argument("--cooldown", type=int, default=None)
    ap.add_argument("--no-trend-filter", action="store_true")
    ap.add_argument("--stop-loss-atr", type=float, default=None)
    ap.add_argument("--take-profit-atr", type=float, default=None)
    ap.add_argument("--max-hold", type=int, default=None)
    ap.add_argument("--fee", type=float, default=None)
    ap.add_argument("--no-short", action="store_true", help="hanya posisi BUY")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="cetak setiap transaksi")
    a = ap.parse_args()

    # ---- muat model + konfigurasi training, lalu override parameter simulasi
    bundle = load_bundle(a.model)
    cfg: Config = bundle["cfg"]
    run_dir, manifest = bundle["run_dir"], bundle["manifest"]
    if a.capital is not None: cfg.initial_capital = a.capital
    if a.sizing is not None: cfg.sizing = a.sizing
    if a.risk_pct is not None: cfg.risk_pct = a.risk_pct
    if a.risk is not None: cfg.risk_per_trade = a.risk
    if a.threshold is not None: cfg.prob_threshold = a.threshold
    if a.min_edge is not None: cfg.min_edge = a.min_edge
    if a.breakeven_r is not None: cfg.breakeven_r = a.breakeven_r
    if a.trail_atr is not None: cfg.trail_atr = a.trail_atr
    if a.cooldown is not None: cfg.cooldown_bars = a.cooldown
    if a.no_trend_filter: cfg.trend_filter = False
    if a.stop_loss_atr is not None: cfg.stop_loss_atr = a.stop_loss_atr
    if a.take_profit_atr is not None: cfg.take_profit_atr = a.take_profit_atr
    if a.max_hold is not None: cfg.max_hold_bars = a.max_hold
    if a.fee is not None: cfg.fee_rate = a.fee
    if a.no_short: cfg.allow_short = False

    print("=" * 72)
    print(" SIMULASI TRADING — memuat data & sinyal model")
    print("=" * 72)

    print(f"   model    : {run_dir.name}")
    scheme = manifest.get("validation_scheme",
                          bundle["metrics"].get("validation_scheme", "holdout"))
    step = pd.Timedelta(hours=24 / cfg.bars_per_day)

    if a.mode == "replay":
        src = run_dir / "wf_predictions.csv"
        if not src.exists():
            raise SystemExit(f"{src} tidak ada (model holdout atau format lama). "
                             f"Pakai --mode forward.")
        pred = pd.read_csv(src)
        print(f"   sinyal   : REPLAY prediksi out-of-sample yang dibuat saat training "
              f"({pred['fold'].nunique()} fold, {len(pred)} candle)")
        signal_mode = "replay prediksi walk-forward (out-of-sample)"

    elif a.mode == "walkforward":
        df_raw = load_data_for_run(cfg, manifest, a.source, a.no_cache, live=False)
        print("   sinyal   : MODEL FOLD dimuat dari disk; tiap periode diprediksi oleh "
              "model yang\n              hanya dilatih dengan data sebelum periode itu")
        pred = predict_folds(bundle, df_raw)
        chk = verify_against_training(pred, run_dir)
        if chk and chk.get("n"):
            ok = chk["max_abs_diff"] < 1e-3
            print(f"   verifikasi: {chk['n']} candle dibandingkan dengan prediksi saat "
                  f"training -> selisih probabilitas maks {chk['max_abs_diff']:.2e}, "
                  f"kelas sama {chk['label_sama_pct']:.2f}% "
                  f"{'(model tersimpan = model yang dievaluasi)' if ok else ''}")
            if not ok:
                print("              selisih > 1e-3: data berbeda dari saat training "
                      "(sumber/periode lain) — hasil tidak identik dengan laporan training")
        signal_mode = "model fold tersimpan (walk-forward out-of-sample)"

    else:   # forward
        df_raw = load_data_for_run(cfg, manifest, a.source, a.no_cache, live=True)
        require_final(bundle)
        pred = predict_frame(bundle, df_raw)
        pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
        if scheme == "walkforward":
            oos_start = pd.Timestamp(manifest.get("data_end", pred["timestamp"].iloc[0])) + step
        else:
            hs = manifest.get("holdout_test_start") or bundle["metrics"].get("test_start_timestamp")
            oos_start = pd.Timestamp(hs) if hs else pred["timestamp"].iloc[0]
        if not a.start:
            pred = pred[pred["timestamp"] >= oos_start]
            n_new = len(pred)
            print(f"   sinyal   : MODEL FINAL dimuat dari disk, forward test pada data "
                  f"yang belum pernah dilihatnya\n              (mulai {oos_start}, "
                  f"{n_new} candle)")
            if n_new < 30:
                raise SystemExit(
                    f"\n   Baru ada {n_new} candle setelah data training berakhir "
                    f"({manifest.get('data_end', '?')}).\n   Forward test butuh data "
                    f"baru — jalankan lagi setelah beberapa hari/minggu, atau pakai "
                    f"--mode walkforward untuk simulasi historis yang tetap out-of-sample.")
            signal_mode = "model final, forward test (out-of-sample)"
        else:
            in_sample = pd.Timestamp(a.start, tz="UTC") < oos_start
            print("   sinyal   : MODEL FINAL dimuat dari disk")
            if in_sample:
                print(f"   PERINGATAN: periode sebelum {oos_start} sudah dilihat model final "
                      f"saat training -> hasil\n              di bagian itu IN-SAMPLE "
                      f"(terlalu optimistis). Untuk data historis pakai --mode walkforward.")
            signal_mode = ("model final (sebagian IN-SAMPLE, optimistis)" if in_sample
                           else "model final, forward test (out-of-sample)")

    # ---- pilih periode
    pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
    if a.start:
        pred = pred[pred["timestamp"] >= pd.Timestamp(a.start, tz="UTC")]
    if a.end:
        end = pd.Timestamp(a.end, tz="UTC")
        if len(a.end.strip()) == 10:          # hanya tanggal -> sertakan sehari penuh
            end = end + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        pred = pred[pred["timestamp"] <= end]
    pred = pred.reset_index(drop=True)

    if len(pred) < 30:
        raise SystemExit("Data pada periode terpilih terlalu sedikit untuk disimulasikan.")

    # ---- jalankan simulasi
    print(f"   bar      : {len(pred)}  |  menjalankan simulasi ...\n")
    sim = Backtester(cfg, threshold_override=a.threshold)
    sim.run(pred, verbose=a.verbose)

    stats, trades, curve = compute_stats(sim, pred)
    stats["sumber_sinyal"] = signal_mode
    print_report(stats, cfg)

    # ---- simpan keluaran
    trades_path = REPORT_DIR / "trades.csv"
    # selalu tulis ulang semua keluaran: bila run ini tanpa transaksi, file dari
    # run sebelumnya tidak boleh tertinggal dan disangka hasil run ini
    for old_png in ("equity_curve.png", "exit_reasons.png"):
        (REPORT_DIR / old_png).unlink(missing_ok=True)
    trades.to_csv(trades_path, index=False)
    plot_equity(curve, trades, cfg, REPORT_DIR / "equity_curve.png")
    if not trades.empty:
        plot_exit_reasons(trades, REPORT_DIR / "exit_reasons.png")
    curve.to_csv(REPORT_DIR / "equity_curve.csv", index=False)
    dump_json(REPORT_DIR / "simulation_summary.json", stats, ensure_ascii=False)

    if not trades.empty:
        print("\n 10 posisi terakhir:")
        cols = ["no", "side", "entry_time", "entry_price", "exit_price",
                "exit_reason", "net_pnl", "r_multiple", "equity_after"]
        print(trades[cols].tail(10).to_string(index=False))

    print("\n Berkas keluaran:")
    print(f"   {trades_path}                 (log semua posisi)")
    print(f"   {REPORT_DIR/'equity_curve.png'}        (grafik ekuitas)")
    print(f"   {REPORT_DIR/'exit_reasons.png'}        (PnL per alasan keluar)")
    print(f"   {REPORT_DIR/'simulation_summary.json'} (ringkasan metrik)")
    print("\n Simulasi historis tidak menjamin hasil di masa depan. "
          "Bukan nasihat keuangan.")


if __name__ == "__main__":
    main()
