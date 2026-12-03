"""
shared/backtest.py — MESIN EKSEKUSI AGEN TRADING
================================================
Dipakai oleh DUA folder:
  * model_building/walk_forward.py -> kalibrasi threshold di blok validasi
  * develop/simulate_trading.py    -> simulasi/backtest di blok test

Aturan eksekusi (realistis, tanpa look-ahead):
  * Sinyal dibaca saat CLOSE candle t; order dieksekusi di OPEN candle t+1.
  * Jarak stop loss / take profit memakai ATR candle t (sudah diketahui saat
    keputusan diambil) — bukan ATR candle entry yang belum selesai.
  * SL/TP dicek terhadap high/low intrabar; bila keduanya tersentuh di candle
    yang sama, SL dianggap lebih dulu (asumsi terburuk).
  * Bila harga gap melewati stop, eksekusi di harga open (bukan di level stop).
  * Penyesuaian stop (breakeven/trailing) memakai harga CLOSE dan baru berlaku
    mulai candle berikutnya.

Manajemen risiko ala trader profesional:
  * Position sizing berbasis risiko: ukuran posisi dihitung agar kerugian bila
    SL kena = risk_pct x ekuitas (default 1%). Volatilitas tinggi -> posisi
    kecil, volatilitas rendah -> posisi besar. Notional dibatasi max_notional.
  * Breakeven: setelah untung >= breakeven_r x R, SL dipindah ke harga entry.
  * Trailing stop: setelah breakeven, SL mengikuti harga sejauh trail_atr x ATR.
  * Cooldown: setelah kena stop loss, jeda cooldown_bars candle (anti revenge
    trading di pasar sideways).
  * Filter tren besar: BUY hanya bila harga di atas EMA tren (50 hari di 1h/4H,
    200 hari di 1D, 52 minggu di 1W, 24 bulan di 1M), SELL hanya bila di
    bawahnya ("trade with the trend").
  * Margin keyakinan: p(arah) harus melebihi p(arah lawan) + min_edge.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, fields

import numpy as np
import pandas as pd

from shared.config import Config

EXIT_REASONS = ["STOP_LOSS", "TRAIL_STOP", "BREAKEVEN", "TAKE_PROFIT",
                "SIGNAL_FLIP", "MAX_BARS", "END_OF_DATA"]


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
    stop_loss: float = 0.0    # SL awal
    take_profit: float = 0.0
    confidence: float = 0.0
    bars_held: int = 0
    exit_reason: str = ""
    gross_pnl: float = 0.0
    fees: float = 0.0
    net_pnl: float = 0.0
    return_pct: float = 0.0   # terhadap notional
    r_multiple: float = 0.0   # net PnL dibagi risiko awal (1R)
    equity_after: float = 0.0
    result: str = ""          # PROFIT | LOSS | BREAKEVEN


@dataclass
class Position:
    side: str
    entry_time: pd.Timestamp
    entry_price: float
    qty: float
    notional: float
    sl_initial: float
    stop: float               # stop aktif (bisa bergeser)
    take_profit: float
    risk_amount: float        # rugi bila SL awal kena (1R, dalam USDT)
    confidence: float
    entry_fee: float
    bars_held: int = 0
    stop_moved: bool = False
    best_close: float = 0.0


# ======================================================================
def decide(row: pd.Series, cfg: Config,
           threshold: float | None = None) -> tuple[str, float] | None:
    """
    SATU-SATUNYA aturan keputusan sinyal — dipakai simulator, kalibrasi
    threshold, dan deployment live, sehingga yang di-backtest = yang dijalankan.
    """
    thr = threshold
    if thr is None:
        thr = float(row["threshold"]) if "threshold" in row.index and \
            pd.notna(row["threshold"]) else cfg.prob_threshold
    p_long, p_short = float(row["p_long"]), float(row["p_short"])

    ok_long = ok_short = True
    if cfg.trend_filter and "trend_ema" in row.index and pd.notna(row["trend_ema"]):
        ok_long = row["close"] > row["trend_ema"]
        ok_short = row["close"] < row["trend_ema"]

    if p_long >= thr and p_long >= p_short + cfg.min_edge and ok_long:
        return "BUY", p_long
    if cfg.allow_short and p_short >= thr and p_short >= p_long + cfg.min_edge and ok_short:
        return "SELL", p_short
    return None


def position_size(equity: float, price: float, atr: float, cfg: Config) -> float:
    """Jumlah BTC: rugi saat SL kena = risk_pct x ekuitas, notional dibatasi."""
    if cfg.sizing == "risk":
        sl_dist = cfg.stop_loss_atr * atr
        if sl_dist <= 0:
            return 0.0
        return min(equity * cfg.risk_pct / sl_dist, equity * cfg.max_notional / price)
    return equity * cfg.risk_per_trade / price


# ======================================================================
class Backtester:
    def __init__(self, cfg: Config, threshold_override: float | None = None):
        self.cfg = cfg
        self.threshold_override = threshold_override
        self.equity = cfg.initial_capital
        self.position: Position | None = None
        self.trades: list[Trade] = []
        self.curve: list[dict] = []
        self._n = 0
        self._cooldown_until = -1

    # -------------------------------------------------------- biaya
    def _fee(self, notional: float) -> float:
        return notional * self.cfg.fee_rate

    def _slip(self, price: float, buying: bool) -> float:
        s = self.cfg.slippage
        return price * (1 + s) if buying else price * (1 - s)

    # ------------------------------------------------------ buka posisi
    def _open(self, side: str, bar: pd.Series, conf: float, atr_signal: float) -> None:
        cfg = self.cfg
        price = self._slip(float(bar["open"]), buying=(side == "BUY"))
        sl_dist = cfg.stop_loss_atr * atr_signal
        tp_dist = cfg.take_profit_atr * atr_signal
        if sl_dist <= 0 or not np.isfinite(sl_dist):
            return

        qty = position_size(self.equity, price, atr_signal, cfg)
        notional = qty * price
        if notional <= 0:
            return

        sl = price - sl_dist if side == "BUY" else price + sl_dist
        tp = price + tp_dist if side == "BUY" else price - tp_dist
        self.position = Position(
            side=side, entry_time=bar["timestamp"], entry_price=price, qty=qty,
            notional=notional, sl_initial=sl, stop=sl, take_profit=tp,
            risk_amount=qty * sl_dist, confidence=conf,
            entry_fee=self._fee(notional), best_close=price)

    # ----------------------------------------------------- tutup posisi
    def _close(self, raw_price: float, when, reason: str, bar_idx: int) -> None:
        p = self.position
        px = self._slip(raw_price, buying=(p.side == "SELL"))
        gross = (px - p.entry_price) * p.qty if p.side == "BUY" \
            else (p.entry_price - px) * p.qty
        fees = p.entry_fee + self._fee(px * p.qty)
        net = gross - fees
        self.equity += net
        self._n += 1

        if reason == "STOP_LOSS" and p.stop_moved:
            beyond = (p.stop > p.entry_price) if p.side == "BUY" else (p.stop < p.entry_price)
            reason = "TRAIL_STOP" if beyond else "BREAKEVEN"
        if reason == "STOP_LOSS":
            self._cooldown_until = bar_idx + self.cfg.cooldown_bars

        self.trades.append(Trade(
            no=self._n, side=p.side, entry_time=str(p.entry_time),
            entry_price=round(p.entry_price, 2), exit_time=str(when),
            exit_price=round(px, 2), qty=round(p.qty, 8),
            notional=round(p.notional, 2), stop_loss=round(p.sl_initial, 2),
            take_profit=round(p.take_profit, 2), confidence=round(p.confidence, 4),
            bars_held=p.bars_held, exit_reason=reason,
            gross_pnl=round(gross, 2), fees=round(fees, 2), net_pnl=round(net, 2),
            return_pct=round(net / p.notional * 100, 4),
            r_multiple=round(net / p.risk_amount, 3) if p.risk_amount > 0 else 0.0,
            equity_after=round(self.equity, 2),
            result="PROFIT" if net > 0 else "LOSS" if net < 0 else "BREAKEVEN",
        ))
        self.position = None

    def _unrealized(self, price: float) -> float:
        p = self.position
        if p is None:
            return 0.0
        return ((price - p.entry_price) * p.qty if p.side == "BUY"
                else (p.entry_price - price) * p.qty)

    # ------------------------------------------------------ keputusan
    def _signal(self, row: pd.Series) -> tuple[str, float] | None:
        return decide(row, self.cfg, self.threshold_override)

    # ----------------------------------------------------------- loop
    def run(self, pred: pd.DataFrame, verbose: bool = False) -> "Backtester":
        cfg = self.cfg
        pending: tuple[str, float, float] | None = None   # (side, conf, atr_signal)
        n = len(pred)

        for i in range(n):
            bar = pred.iloc[i]
            o, hi, lo, cl = (float(bar["open"]), float(bar["high"]),
                             float(bar["low"]), float(bar["close"]))

            # 1. eksekusi order dari sinyal candle sebelumnya
            if pending is not None and self.position is None:
                self._open(pending[0], bar, pending[1], pending[2])
                if verbose and self.position:
                    p = self.position
                    print(f"   {bar['timestamp']}  OPEN  {p.side:<4} @ {p.entry_price:,.2f} "
                          f"SL {p.stop:,.2f} TP {p.take_profit:,.2f} qty {p.qty:.4f}")
            pending = None

            # 2. kelola posisi terbuka
            if self.position is not None:
                p = self.position
                p.bars_held += 1
                long = p.side == "BUY"
                hit_sl = lo <= p.stop if long else hi >= p.stop
                hit_tp = hi >= p.take_profit if long else lo <= p.take_profit

                if hit_sl:                 # gap melewati stop -> isi di open
                    fill = min(p.stop, o) if long else max(p.stop, o)
                    self._close(fill, bar["timestamp"], "STOP_LOSS", i)
                elif hit_tp:
                    fill = max(p.take_profit, o) if long else min(p.take_profit, o)
                    self._close(fill, bar["timestamp"], "TAKE_PROFIT", i)
                elif p.bars_held >= cfg.max_hold_bars:
                    self._close(cl, bar["timestamp"], "MAX_BARS", i)
                else:
                    sig = self._signal(bar)
                    if sig is not None and sig[0] != p.side:
                        self._close(cl, bar["timestamp"], "SIGNAL_FLIP", i)

                # 3. geser stop (berlaku mulai candle berikutnya)
                if self.position is not None:
                    p = self.position
                    one_r = abs(p.entry_price - p.sl_initial)
                    atr_now = float(bar["atr"])
                    if long:
                        p.best_close = max(p.best_close, cl)
                        gain = p.best_close - p.entry_price
                    else:
                        p.best_close = min(p.best_close, cl)
                        gain = p.entry_price - p.best_close
                    if cfg.breakeven_r > 0 and gain >= cfg.breakeven_r * one_r:
                        new_stop = p.entry_price
                        if cfg.trail_atr > 0:
                            trail = (p.best_close - cfg.trail_atr * atr_now) if long \
                                else (p.best_close + cfg.trail_atr * atr_now)
                            new_stop = max(new_stop, trail) if long else min(new_stop, trail)
                        if (long and new_stop > p.stop) or (not long and new_stop < p.stop):
                            p.stop = new_stop
                            p.stop_moved = True

                if verbose and self.trades and self.trades[-1].exit_time == str(bar["timestamp"]):
                    t = self.trades[-1]
                    print(f"   {bar['timestamp']}  CLOSE {t.side:<4} @ {t.exit_price:,.2f} "
                          f"{t.exit_reason:<12} PnL {t.net_pnl:+,.2f} ({t.r_multiple:+.2f}R)")

            # 4. sinyal baru (dieksekusi di open candle berikutnya)
            if self.position is None and i < n - 1 and i >= self._cooldown_until:
                sig = self._signal(bar)
                if sig is not None:
                    pending = (sig[0], sig[1], float(bar["atr"]))

            # 5. ekuitas mark-to-market
            self.curve.append({
                "timestamp": bar["timestamp"], "price": cl,
                "equity": self.equity + self._unrealized(cl),
                "in_position": 0 if self.position is None else
                               (1 if self.position.side == "BUY" else -1),
            })

        if self.position is not None:
            last = pred.iloc[-1]
            self._close(float(last["close"]), last["timestamp"], "END_OF_DATA", n - 1)
            self.curve[-1]["equity"] = self.equity
        return self


# ======================================================================
# Metrik
# ======================================================================
def compute_stats(bt: Backtester, pred: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    cfg = bt.cfg
    trades = pd.DataFrame([asdict(t) for t in bt.trades],
                          columns=[f.name for f in fields(Trade)])
    curve = pd.DataFrame(bt.curve)
    cap0, cap1 = cfg.initial_capital, bt.equity
    net = cap1 - cap0

    eq = curve["equity"].to_numpy(dtype="float64") if len(curve) else np.array([cap0])
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    ret_bar = np.diff(eq) / np.clip(eq[:-1], 1e-9, None) if len(eq) > 1 else np.array([0.0])
    ann = np.sqrt(cfg.bars_per_year)
    sd = np.std(ret_bar)
    sharpe = float(np.mean(ret_bar) / sd * ann) if sd > 0 else 0.0
    downside = ret_bar[ret_bar < 0]
    sortino = (float(np.mean(ret_bar) / np.std(downside) * ann)
               if downside.size and np.std(downside) > 0 else 0.0)
    years = max(len(pred), 1) / cfg.bars_per_year
    roi_ann = ((cap1 / cap0) ** (1 / years) - 1) * 100 if cap1 > 0 and years > 0 else -100.0
    mdd = float(dd.min() * 100)

    bh_entry = float(pred["open"].iloc[0]) * (1 + cfg.slippage)
    bh_exit = float(pred["close"].iloc[-1]) * (1 - cfg.slippage)
    bh_ret = (bh_exit / bh_entry - 1) * 100
    bh_eq = pred["close"].to_numpy(dtype="float64")
    bh_dd = float(((bh_eq - np.maximum.accumulate(bh_eq)) / np.maximum.accumulate(bh_eq)).min() * 100)

    stats: dict = {
        "periode_mulai": str(pred["timestamp"].iloc[0]),
        "periode_akhir": str(pred["timestamp"].iloc[-1]),
        "jumlah_bar": int(len(pred)),
        "modal_awal": round(cap0, 2),
        "modal_akhir": round(cap1, 2),
        "net_pnl": round(net, 2),
        "return_pct": round(net / cap0 * 100, 2),
        "roi_pct": round(net / cap0 * 100, 2),
        "roi_tahunan_pct": round(roi_ann, 2),
        "max_drawdown_pct": round(mdd, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(roi_ann / abs(mdd), 3) if mdd < 0 else 0.0,
        "exposure_pct": round(float((curve["in_position"] != 0).mean() * 100), 2)
        if len(curve) else 0.0,
        "buy_hold_return_pct": round(bh_ret, 2),
        "buy_hold_max_drawdown_pct": round(bh_dd, 2),
        "outperformance_pct": round(net / cap0 * 100 - bh_ret, 2),
    }

    if trades.empty:
        stats.update({"total_posisi": 0, "sqn": 0.0,
                      "catatan": "Tidak ada posisi dibuka pada periode ini."})
        return stats, trades, curve

    wins = trades[trades["net_pnl"] > 0]
    losses = trades[trades["net_pnl"] < 0]
    buys = trades[trades["side"] == "BUY"]
    sells = trades[trades["side"] == "SELL"]
    gp, gl = float(wins["net_pnl"].sum()), float(-losses["net_pnl"].sum())
    r = trades["r_multiple"].to_numpy(dtype="float64")
    sqn = float(np.sqrt(len(r)) * r.mean() / r.std()) if len(r) > 1 and r.std() > 0 else 0.0
    ex = trades["exit_reason"].value_counts().to_dict()
    sl_tr = trades[trades["exit_reason"] == "STOP_LOSS"]

    stats.update({
        "total_posisi": int(len(trades)),
        "posisi_buy_long": int(len(buys)),
        "posisi_sell_short": int(len(sells)),
        "posisi_profit": int(len(wins)),
        "posisi_loss": int(len(losses)),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 2),
        "total_profit": round(gp, 2),
        "total_loss": round(-gl, 2),
        "total_fee": round(float(trades["fees"].sum()), 2),
        "profit_factor": round(gp / gl, 3) if gl > 0 else float("inf"),
        "rata_profit_per_win": round(float(wins["net_pnl"].mean()), 2) if len(wins) else 0.0,
        "rata_loss_per_loss": round(float(losses["net_pnl"].mean()), 2) if len(losses) else 0.0,
        "profit_terbesar": round(float(trades["net_pnl"].max()), 2),
        "loss_terbesar": round(float(trades["net_pnl"].min()), 2),
        "expectancy_per_posisi": round(float(trades["net_pnl"].mean()), 2),
        "expectancy_r": round(float(r.mean()), 3),
        "sqn": round(sqn, 3),
        "rata_bar_per_posisi": round(float(trades["bars_held"].mean()), 1),
        "stop_loss_kena": int(len(sl_tr)),
        "stop_loss_pct_dari_posisi": round(len(sl_tr) / len(trades) * 100, 2),
        "stop_loss_total_kerugian": round(float(sl_tr["net_pnl"].sum()), 2),
        "take_profit_kena": int(ex.get("TAKE_PROFIT", 0)),
        "alasan_keluar": {k: int(ex.get(k, 0)) for k in EXIT_REASONS},
        "buy_win_rate_pct": round(float((buys["net_pnl"] > 0).mean() * 100), 2) if len(buys) else 0.0,
        "buy_net_pnl": round(float(buys["net_pnl"].sum()), 2),
        "sell_win_rate_pct": round(float((sells["net_pnl"] > 0).mean() * 100), 2) if len(sells) else 0.0,
        "sell_net_pnl": round(float(sells["net_pnl"].sum()), 2),
    })
    return stats, trades, curve


def backtest(pred: pd.DataFrame, cfg: Config,
             threshold_override: float | None = None) -> dict:
    """Jalankan backtest singkat dan kembalikan statistiknya saja."""
    bt = Backtester(cfg, threshold_override=threshold_override).run(pred)
    return compute_stats(bt, pred)[0]
