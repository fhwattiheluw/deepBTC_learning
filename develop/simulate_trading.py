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

Secara default sinyal diambil dari `artifacts/wf_predictions.csv`, yaitu
prediksi WALK-FORWARD: setiap bar diprediksi oleh model yang hanya dilatih
dengan data sebelum bar tersebut. Inilah satu-satunya cara backtest yang
bebas dari kebocoran data masa depan. Gunakan `--signals model` bila ingin
memakai model final untuk memprediksi ulang seluruh periode (nilainya akan
terlihat lebih bagus, tetapi optimistis dan tidak realistis).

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
    python develop/simulate_trading.py                      # sinyal walk-forward OOS
    python develop/simulate_trading.py --signals model     # pakai model final
    python develop/simulate_trading.py --period all
    python develop/simulate_trading.py --start 2025-01-01 --end 2025-06-30
    python develop/simulate_trading.py --capital 5000 --stop-loss-atr 1.5 --threshold 0.5
    python develop/simulate_trading.py --no-short           # hanya posisi BUY
===============================================================================
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import json
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from shared import viz
from shared.config import ARTIFACT_DIR, REPORT_DIR, Config
from model_building.data_collection import collect
from develop.deployment import load_bundle, predict_frame

EXIT_REASONS = ["STOP_LOSS", "TAKE_PROFIT", "SIGNAL_FLIP", "MAX_BARS", "END_OF_DATA"]


# ======================================================================
# Struktur data
# ======================================================================
@dataclass
class Trade:
    no: int
    side: str                 # BUY | SELL
    entry_time: str
    entry_price: float
    exit_time: str = ""
    exit_price: float = 0.0
    qty: float = 0.0
    notional: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    confidence: float = 0.0
    bars_held: int = 0
    exit_reason: str = ""
    gross_pnl: float = 0.0
    fees: float = 0.0
    net_pnl: float = 0.0
    return_pct: float = 0.0
    equity_after: float = 0.0
    result: str = ""          # PROFIT | LOSS | BREAKEVEN


@dataclass
class Position:
    side: str
    entry_time: pd.Timestamp
    entry_price: float
    qty: float
    notional: float
    stop_loss: float
    take_profit: float
    confidence: float
    entry_fee: float
    bars_held: int = 0


# ======================================================================
# Mesin simulasi
# ======================================================================
class TradingSimulator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.equity = cfg.initial_capital
        self.position: Position | None = None
        self.trades: list[Trade] = []
        self.curve: list[dict] = []
        self._n = 0

    # -------------------------------------------------- biaya transaksi
    def _cost(self, notional: float) -> float:
        return notional * (self.cfg.fee_rate + self.cfg.slippage)

    def _fill_price(self, price: float, side: str, opening: bool) -> float:
        """Slippage: beli selalu sedikit lebih mahal, jual sedikit lebih murah."""
        s = self.cfg.slippage
        buying = (side == "BUY") if opening else (side == "SELL")
        return price * (1 + s) if buying else price * (1 - s)

    # ------------------------------------------------------- buka posisi
    def open_position(self, side: str, bar: pd.Series, confidence: float) -> None:
        cfg = self.cfg
        price = self._fill_price(float(bar["open"]), side, opening=True)
        atr = float(bar["atr"])
        notional = self.equity * cfg.risk_per_trade
        qty = notional / price

        if side == "BUY":
            sl = price - cfg.stop_loss_atr * atr
            tp = price + cfg.take_profit_atr * atr
        else:
            sl = price + cfg.stop_loss_atr * atr
            tp = price - cfg.take_profit_atr * atr

        fee = self._cost(notional)
        self.position = Position(side=side, entry_time=bar["timestamp"],
                                 entry_price=price, qty=qty, notional=notional,
                                 stop_loss=sl, take_profit=tp,
                                 confidence=confidence, entry_fee=fee)

    # ----------------------------------------------------- tutup posisi
    def close_position(self, exit_price: float, exit_time, reason: str) -> None:
        p = self.position
        assert p is not None
        px = self._fill_price(exit_price, p.side, opening=False)

        gross = (px - p.entry_price) * p.qty if p.side == "BUY" \
            else (p.entry_price - px) * p.qty
        exit_fee = self._cost(px * p.qty)
        fees = p.entry_fee + exit_fee
        net = gross - fees
        self.equity += net
        self._n += 1

        self.trades.append(Trade(
            no=self._n, side=p.side, entry_time=str(p.entry_time),
            entry_price=round(p.entry_price, 2), exit_time=str(exit_time),
            exit_price=round(px, 2), qty=round(p.qty, 8),
            notional=round(p.notional, 2), stop_loss=round(p.stop_loss, 2),
            take_profit=round(p.take_profit, 2), confidence=round(p.confidence, 4),
            bars_held=p.bars_held, exit_reason=reason,
            gross_pnl=round(gross, 2), fees=round(fees, 2), net_pnl=round(net, 2),
            return_pct=round(net / p.notional * 100, 4),
            equity_after=round(self.equity, 2),
            result="PROFIT" if net > 0 else "LOSS" if net < 0 else "BREAKEVEN",
        ))
        self.position = None

    # ------------------------------------------------- nilai mark-to-market
    def _unrealized(self, price: float) -> float:
        p = self.position
        if p is None:
            return 0.0
        return ((price - p.entry_price) * p.qty if p.side == "BUY"
                else (p.entry_price - price) * p.qty)

    # ---------------------------------------------------------- run loop
    def run(self, pred: pd.DataFrame, verbose: bool = False) -> None:
        """
        pred: DataFrame berisi timestamp, open/high/low/close, atr, p_long/p_short.
        Sinyal bar i dieksekusi di open bar i+1.
        """
        cfg = self.cfg
        pending: tuple[str, float] | None = None       # (side, confidence)

        for i in range(len(pred)):
            bar = pred.iloc[i]
            price_open = float(bar["open"])
            high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])

            # ---- 1. eksekusi order yang tertunda dari bar sebelumnya
            if pending is not None and self.position is None:
                side, conf = pending
                self.open_position(side, bar, conf)
                if verbose:
                    p = self.position
                    print(f"   {bar['timestamp']}  OPEN  {side:<4} @ {p.entry_price:,.2f} "
                          f"SL {p.stop_loss:,.2f} TP {p.take_profit:,.2f}")
            pending = None

            # ---- 2. kelola posisi terbuka pada bar ini
            if self.position is not None:
                p = self.position
                p.bars_held += 1
                hit_sl = (low <= p.stop_loss) if p.side == "BUY" else (high >= p.stop_loss)
                hit_tp = (high >= p.take_profit) if p.side == "BUY" else (low <= p.take_profit)

                if hit_sl:                       # worst case: stop loss diprioritaskan
                    self.close_position(p.stop_loss, bar["timestamp"], "STOP_LOSS")
                elif hit_tp:
                    self.close_position(p.take_profit, bar["timestamp"], "TAKE_PROFIT")
                elif p.bars_held >= cfg.max_hold_bars:
                    self.close_position(close, bar["timestamp"], "MAX_BARS")
                else:
                    # sinyal berbalik arah -> tutup posisi
                    flip = ((p.side == "BUY" and bar["p_short"] >= cfg.prob_threshold
                             and bar["p_short"] > bar["p_long"]) or
                            (p.side == "SELL" and bar["p_long"] >= cfg.prob_threshold
                             and bar["p_long"] > bar["p_short"]))
                    if flip:
                        self.close_position(close, bar["timestamp"], "SIGNAL_FLIP")

                if verbose and self.trades and self.trades[-1].exit_time == str(bar["timestamp"]):
                    t = self.trades[-1]
                    print(f"   {bar['timestamp']}  CLOSE {t.side:<4} @ {t.exit_price:,.2f} "
                          f"{t.exit_reason:<12} PnL {t.net_pnl:+,.2f} "
                          f"-> equity {t.equity_after:,.2f}")

            # ---- 3. sinyal baru untuk dieksekusi di bar berikutnya
            if self.position is None and i < len(pred) - 1:
                p_long, p_short = float(bar["p_long"]), float(bar["p_short"])
                if p_long >= cfg.prob_threshold and p_long > p_short:
                    pending = ("BUY", p_long)
                elif cfg.allow_short and p_short >= cfg.prob_threshold and p_short > p_long:
                    pending = ("SELL", p_short)

            # ---- 4. catat ekuitas (mark to market)
            self.curve.append({
                "timestamp": bar["timestamp"],
                "price": close,
                "equity": self.equity + self._unrealized(close),
                "in_position": 0 if self.position is None else
                               (1 if self.position.side == "BUY" else -1),
            })

        # ---- tutup paksa di akhir data
        if self.position is not None:
            last = pred.iloc[-1]
            self.close_position(float(last["close"]), last["timestamp"], "END_OF_DATA")
            self.curve[-1]["equity"] = self.equity


# ======================================================================
# Metrik hasil simulasi
# ======================================================================
def compute_stats(sim: TradingSimulator, pred: pd.DataFrame) -> dict:
    cfg = sim.cfg
    trades = pd.DataFrame([asdict(t) for t in sim.trades])
    curve = pd.DataFrame(sim.curve)

    cap0 = cfg.initial_capital
    cap1 = sim.equity
    net = cap1 - cap0

    stats: dict = {
        "periode_mulai": str(pred["timestamp"].iloc[0]),
        "periode_akhir": str(pred["timestamp"].iloc[-1]),
        "jumlah_bar": int(len(pred)),
        "modal_awal": round(cap0, 2),
        "modal_akhir": round(cap1, 2),
        "net_pnl": round(net, 2),
        "return_pct": round(net / cap0 * 100, 2),
        "roi_pct": round(net / cap0 * 100, 2),
        "roi_tahunan_pct": round(
            ((cap1 / cap0) ** (cfg.bars_per_year / max(len(pred), 1)) - 1) * 100, 2)
        if cap1 > 0 else -100.0,
    }

    if trades.empty:
        stats.update({"total_posisi": 0,
                      "catatan": "Tidak ada posisi dibuka — turunkan --threshold."})
        return stats, trades, curve

    wins = trades[trades["net_pnl"] > 0]
    losses = trades[trades["net_pnl"] < 0]
    buys = trades[trades["side"] == "BUY"]
    sells = trades[trades["side"] == "SELL"]
    gross_profit = float(wins["net_pnl"].sum())
    gross_loss = float(-losses["net_pnl"].sum())

    # --- drawdown & risk-adjusted return
    eq = curve["equity"].to_numpy(dtype="float64")
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    ret_bar = np.diff(eq) / np.clip(eq[:-1], 1e-9, None)
    ann = np.sqrt(cfg.bars_per_year)
    sharpe = float(np.mean(ret_bar) / np.std(ret_bar) * ann) if np.std(ret_bar) > 0 else 0.0
    downside = ret_bar[ret_bar < 0]
    sortino = (float(np.mean(ret_bar) / np.std(downside) * ann)
               if downside.size and np.std(downside) > 0 else 0.0)

    # --- buy & hold pembanding
    bh_entry = float(pred["open"].iloc[0]) * (1 + cfg.slippage)
    bh_exit = float(pred["close"].iloc[-1]) * (1 - cfg.slippage)
    bh_ret = (bh_exit / bh_entry - 1) * 100

    exit_counts = trades["exit_reason"].value_counts().to_dict()
    sl_trades = trades[trades["exit_reason"] == "STOP_LOSS"]

    stats.update({
        # ---------- posisi ----------
        "total_posisi": int(len(trades)),
        "posisi_buy_long": int(len(buys)),
        "posisi_sell_short": int(len(sells)),
        "posisi_profit": int(len(wins)),
        "posisi_loss": int(len(losses)),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 2),
        # ---------- profit & loss ----------
        "total_profit": round(gross_profit, 2),
        "total_loss": round(-gross_loss, 2),
        "total_fee": round(float(trades["fees"].sum()), 2),
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss > 0 else float("inf"),
        "rata_profit_per_win": round(float(wins["net_pnl"].mean()), 2) if len(wins) else 0.0,
        "rata_loss_per_loss": round(float(losses["net_pnl"].mean()), 2) if len(losses) else 0.0,
        "profit_terbesar": round(float(trades["net_pnl"].max()), 2),
        "loss_terbesar": round(float(trades["net_pnl"].min()), 2),
        "expectancy_per_posisi": round(float(trades["net_pnl"].mean()), 2),
        "rata_bar_per_posisi": round(float(trades["bars_held"].mean()), 1),
        # ---------- stop loss ----------
        "stop_loss_kena": int(len(sl_trades)),
        "stop_loss_pct_dari_posisi": round(len(sl_trades) / len(trades) * 100, 2),
        "stop_loss_total_kerugian": round(float(sl_trades["net_pnl"].sum()), 2),
        "take_profit_kena": int(exit_counts.get("TAKE_PROFIT", 0)),
        "alasan_keluar": {k: int(exit_counts.get(k, 0)) for k in EXIT_REASONS},
        # ---------- risiko ----------
        "max_drawdown_pct": round(float(dd.min() * 100), 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        # ---------- per sisi posisi ----------
        "buy_win_rate_pct": round(float((buys["net_pnl"] > 0).mean() * 100), 2) if len(buys) else 0.0,
        "buy_net_pnl": round(float(buys["net_pnl"].sum()), 2),
        "sell_win_rate_pct": round(float((sells["net_pnl"] > 0).mean() * 100), 2) if len(sells) else 0.0,
        "sell_net_pnl": round(float(sells["net_pnl"].sum()), 2),
        # ---------- pembanding ----------
        "buy_hold_return_pct": round(bh_ret, 2),
        "outperformance_pct": round(net / cap0 * 100 - bh_ret, 2),
    })
    return stats, trades, curve


# ======================================================================
# Laporan
# ======================================================================
def print_report(s: dict, cfg: Config) -> None:
    line = "=" * 72
    print(f"\n{line}\n HASIL SIMULASI TRADING BTC — MODEL DEEP LEARNING\n{line}")
    print(f" Periode   : {s['periode_mulai']}  ->  {s['periode_akhir']}")
    print(f" Jumlah bar: {s['jumlah_bar']} ({cfg.interval})")
    print(f" Parameter : threshold {cfg.prob_threshold} | SL {cfg.stop_loss_atr}xATR | "
          f"TP {cfg.take_profit_atr}xATR | risiko {cfg.risk_per_trade*100:.0f}%/posisi | "
          f"fee {cfg.fee_rate*100:.3f}%")

    if s.get("total_posisi", 0) == 0:
        print(f"\n {s.get('catatan', 'Tidak ada posisi.')}\n{line}")
        return

    print(f"\n{'-'*72}\n MODAL & HASIL AKHIR\n{'-'*72}")
    print(f" Modal awal              : {s['modal_awal']:>14,.2f} USDT")
    print(f" Modal akhir             : {s['modal_akhir']:>14,.2f} USDT")
    print(f" NET PnL                 : {s['net_pnl']:>+14,.2f} USDT  "
          f"({s['return_pct']:+.2f}%)")
    print(f" Total biaya (fee+slip)  : {s['total_fee']:>14,.2f} USDT")

    print(f"\n{'-'*72}\n POSISI\n{'-'*72}")
    print(f" Total posisi            : {s['total_posisi']:>14}")
    print(f" Posisi BUY  (long)      : {s['posisi_buy_long']:>14}   "
          f"win rate {s['buy_win_rate_pct']:.1f}%   PnL {s['buy_net_pnl']:+,.2f}")
    print(f" Posisi SELL (short)     : {s['posisi_sell_short']:>14}   "
          f"win rate {s['sell_win_rate_pct']:.1f}%   PnL {s['sell_net_pnl']:+,.2f}")
    print(f" Posisi profit / loss    : {s['posisi_profit']:>7} / {s['posisi_loss']:<6}"
          f"  win rate total {s['win_rate_pct']:.2f}%")
    print(f" Rata-rata lama posisi   : {s['rata_bar_per_posisi']:>14} bar")

    print(f"\n{'-'*72}\n PROFIT & LOSS\n{'-'*72}")
    print(f" TOTAL PROFIT (menang)   : {s['total_profit']:>+14,.2f} USDT")
    print(f" TOTAL LOSS   (kalah)    : {s['total_loss']:>+14,.2f} USDT")
    print(f" Profit factor           : {s['profit_factor']:>14}")
    print(f" Rata-rata profit/menang : {s['rata_profit_per_win']:>+14,.2f} USDT")
    print(f" Rata-rata loss/kalah    : {s['rata_loss_per_loss']:>+14,.2f} USDT")
    print(f" Profit terbesar         : {s['profit_terbesar']:>+14,.2f} USDT")
    print(f" Loss terbesar           : {s['loss_terbesar']:>+14,.2f} USDT")
    print(f" Expectancy per posisi   : {s['expectancy_per_posisi']:>+14,.2f} USDT")

    print(f"\n{'-'*72}\n STOP LOSS & ALASAN KELUAR\n{'-'*72}")
    print(f" STOP LOSS tersentuh     : {s['stop_loss_kena']:>14}   "
          f"({s['stop_loss_pct_dari_posisi']:.1f}% dari semua posisi)")
    print(f" Kerugian dari stop loss : {s['stop_loss_total_kerugian']:>+14,.2f} USDT")
    print(f" TAKE PROFIT tersentuh   : {s['take_profit_kena']:>14}")
    for reason, n in s["alasan_keluar"].items():
        if n:
            print(f"   - {reason:<22}: {n:>12}")

    print(f"\n{'-'*72}\n RISIKO & PEMBANDING\n{'-'*72}")
    print(f" Max drawdown            : {s['max_drawdown_pct']:>14.2f}%")
    print(f" Sharpe ratio (disetahun): {s['sharpe_ratio']:>14}")
    print(f" Sortino ratio           : {s['sortino_ratio']:>14}")
    print(f" Return Buy & Hold       : {s['buy_hold_return_pct']:>+14.2f}%")
    print(f" Selisih vs Buy & Hold   : {s['outperformance_pct']:>+14.2f}%")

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

    ax.plot(t, strat, color=viz.S1, linewidth=2, label="Strategi DNN")
    ax.plot(t, bh, color=viz.S2, linewidth=2, label="Buy & Hold")
    ax.axhline(0, color=viz.NEUTRAL, linewidth=1)

    # label langsung pada ujung seri
    ax.annotate(f"Strategi {strat.iloc[-1]:+.1f}%", (t.iloc[-1], strat.iloc[-1]),
                xytext=(6, 0), textcoords="offset points", color=viz.TEXT,
                fontsize=9, va="center")
    ax.annotate(f"Buy & Hold {bh.iloc[-1]:+.1f}%", (t.iloc[-1], bh.iloc[-1]),
                xytext=(6, 0), textcoords="offset points", color=viz.TEXT,
                fontsize=9, va="center")

    viz.style_axes(ax, "Kurva ekuitas — strategi DNN vs Buy & Hold",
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
# MAIN
# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Simulasi trading BTC dengan model DNN")
    ap.add_argument("--signals", default="auto",
                    choices=["auto", "walkforward", "model"],
                    help="auto = pakai prediksi walk-forward bila tersedia; "
                         "walkforward = wajib pakai prediksi OOS tiap fold; "
                         "model = prediksi ulang dengan model final")
    ap.add_argument("--period", default="test", choices=["test", "all"],
                    help="test = out-of-sample (default), all = seluruh data")
    ap.add_argument("--start", default="", help="tanggal mulai, mis. 2025-01-01")
    ap.add_argument("--end", default="", help="tanggal akhir")
    ap.add_argument("--capital", type=float, default=None)
    ap.add_argument("--risk", type=float, default=None, help="porsi ekuitas per posisi")
    ap.add_argument("--threshold", type=float, default=None, help="prob. minimum sinyal")
    ap.add_argument("--stop-loss-atr", type=float, default=None)
    ap.add_argument("--take-profit-atr", type=float, default=None)
    ap.add_argument("--max-hold", type=int, default=None)
    ap.add_argument("--fee", type=float, default=None)
    ap.add_argument("--no-short", action="store_true", help="hanya posisi BUY")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="cetak setiap transaksi")
    a = ap.parse_args()

    # ---- muat model + konfigurasi training, lalu override parameter simulasi
    bundle = load_bundle()
    cfg: Config = bundle["cfg"]
    if a.capital is not None: cfg.initial_capital = a.capital
    if a.risk is not None: cfg.risk_per_trade = a.risk
    if a.threshold is not None: cfg.prob_threshold = a.threshold
    if a.stop_loss_atr is not None: cfg.stop_loss_atr = a.stop_loss_atr
    if a.take_profit_atr is not None: cfg.take_profit_atr = a.take_profit_atr
    if a.max_hold is not None: cfg.max_hold_bars = a.max_hold
    if a.fee is not None: cfg.fee_rate = a.fee
    if a.no_short: cfg.allow_short = False

    print("=" * 72)
    print(" SIMULASI TRADING — memuat data & sinyal model")
    print("=" * 72)

    # ---- sumber sinyal
    wf_path = ARTIFACT_DIR / "wf_predictions.csv"
    use_wf = (a.signals == "walkforward"
              or (a.signals == "auto" and wf_path.exists()))

    if use_wf:
        if not wf_path.exists():
            raise SystemExit(f"{wf_path} tidak ada. Jalankan training dengan "
                             f"--validation walkforward lebih dulu.")
        pred = pd.read_csv(wf_path)
        n_folds = pred["fold"].nunique() if "fold" in pred.columns else 0
        print(f"   sinyal   : prediksi OUT-OF-SAMPLE walk-forward "
              f"({n_folds} fold, {len(pred)} bar)")
        print(f"   catatan  : setiap bar diprediksi oleh model yang HANYA "
              f"dilatih dengan data sebelumnya")
        signal_mode = "walk-forward out-of-sample"
    else:
        df_raw = collect(cfg, use_cache=not a.no_cache)
        pred = predict_frame(bundle, df_raw)
        print("   sinyal   : model final (prediksi ulang seluruh periode)")
        signal_mode = "model final"

    # ---- pilih periode
    pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
    if a.start:
        pred = pred[pred["timestamp"] >= pd.Timestamp(a.start, tz="UTC")]
    if a.end:
        pred = pred[pred["timestamp"] <= pd.Timestamp(a.end, tz="UTC")]
    if a.period == "test" and not (a.start or a.end) and not use_wf:
        ts = bundle["metrics"].get("test_start_timestamp")
        if ts:
            pred = pred[pred["timestamp"] >= pd.Timestamp(ts)]
            print(f"   periode  : TEST / out-of-sample mulai {ts}")
    pred = pred.reset_index(drop=True)

    if len(pred) < 30:
        raise SystemExit("Data pada periode terpilih terlalu sedikit untuk disimulasikan.")

    # ---- jalankan simulasi
    print(f"   bar      : {len(pred)}  |  menjalankan simulasi ...\n")
    sim = TradingSimulator(cfg)
    sim.run(pred, verbose=a.verbose)

    stats, trades, curve = compute_stats(sim, pred)
    stats["sumber_sinyal"] = signal_mode
    print_report(stats, cfg)

    # ---- simpan keluaran
    trades_path = REPORT_DIR / "trades.csv"
    if not trades.empty:
        trades.to_csv(trades_path, index=False)
        plot_equity(curve, trades, cfg, REPORT_DIR / "equity_curve.png")
        plot_exit_reasons(trades, REPORT_DIR / "exit_reasons.png")
    curve.to_csv(REPORT_DIR / "equity_curve.csv", index=False)
    (REPORT_DIR / "simulation_summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    if not trades.empty:
        print("\n 10 posisi terakhir:")
        cols = ["no", "side", "entry_time", "entry_price", "exit_price",
                "exit_reason", "net_pnl", "return_pct", "equity_after"]
        print(trades[cols].tail(10).to_string(index=False))

    print(f"\n Berkas keluaran:")
    print(f"   {trades_path}                 (log semua posisi)")
    print(f"   {REPORT_DIR/'equity_curve.png'}        (grafik ekuitas)")
    print(f"   {REPORT_DIR/'exit_reasons.png'}        (PnL per alasan keluar)")
    print(f"   {REPORT_DIR/'simulation_summary.json'} (ringkasan metrik)")
    print("\n Simulasi historis tidak menjamin hasil di masa depan. "
          "Bukan nasihat keuangan.")


if __name__ == "__main__":
    main()
