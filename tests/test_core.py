"""
Tes untuk bagian yang, bila salah, membuat backtest "berbohong":
kebocoran data masa depan, definisi label, matematika eksekusi, split
walk-forward, pembersihan data, dan monitoring drift.

Jalankan:  python -m pytest -q
"""

import json

import numpy as np
import pandas as pd
import pytest

from shared.backtest import Backtester, compute_stats, decide
from shared.config import Config, dump_json, interval_offset, json_safe
from shared.drift import _bin_props, psi
from model_building.data_collection import _cache_usable, clean_ohlcv, fetch_synthetic
from model_building.features import (average_true_range, build_features,
                                     triple_barrier_labels)
from model_building.walk_forward import NO_TRADE, make_folds


# ----------------------------------------------------------------- helper
def synthetic(days: int = 125) -> pd.DataFrame:
    return clean_ohlcv(fetch_synthetic("1h", days), "1h", verbose=False)


def frame(bars: list[dict], start="2026-01-01") -> pd.DataFrame:
    """DataFrame prediksi kecil untuk menguji mesin backtest."""
    ts = pd.date_range(start, periods=len(bars), freq="h", tz="UTC")
    base = {"atr": 1.0, "p_short": 0.0, "p_flat": 1.0, "p_long": 0.0}
    rows = []
    for t, b in zip(ts, bars):
        r = {**base, **b, "timestamp": t}
        r.setdefault("open", r["close"])
        r.setdefault("high", max(r["open"], r["close"]))
        r.setdefault("low", min(r["open"], r["close"]))
        rows.append(r)
    return pd.DataFrame(rows)


def plain_cfg(**kw) -> Config:
    """Tanpa biaya, filter, dan cooldown agar angka mudah diverifikasi."""
    base = dict(fee_rate=0.0, slippage=0.0, trend_filter=False, min_edge=0.0,
                cooldown_bars=0, sizing="fixed", risk_per_trade=1.0,
                prob_threshold=0.5, breakeven_r=0.0, trail_atr=0.0)
    base.update(kw)
    return Config(**base)


SIGNAL_BUY = {"close": 100.0, "p_long": 0.9, "p_flat": 0.1}


# =================================================================== label
def _brute_label(o, h, l, a, t, cfg):
    e = o[t + 1]
    res_l = res_s = 0
    for k in range(1, cfg.horizon + 1):
        hh, ll = h[t + k], l[t + k]
        if res_l == 0:
            if ll <= e - cfg.stop_loss_atr * a[t]:
                res_l = -1
            elif hh >= e + cfg.take_profit_atr * a[t]:
                res_l = 1
        if res_s == 0:
            if hh >= e + cfg.stop_loss_atr * a[t]:
                res_s = -1
            elif ll <= e - cfg.take_profit_atr * a[t]:
                res_s = 1
    return 2 if res_l == 1 else 0 if res_s == 1 else 1


def test_triple_barrier_matches_bruteforce():
    cfg = Config()
    df = synthetic(60)
    atr = average_true_range(df, cfg.atr_period)
    lab = triple_barrier_labels(df, atr, cfg)
    o, h, l = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy()
    a = atr.to_numpy()
    n = len(df)
    for t in range(0, n - cfg.horizon):
        assert lab[t] == _brute_label(o, h, l, a, t, cfg), f"label salah di t={t}"


def test_triple_barrier_tail_is_unlabeled_exactly():
    cfg = Config()
    df = synthetic(30)
    lab = triple_barrier_labels(df, average_true_range(df), cfg)
    n, H = len(df), cfg.horizon
    assert (lab[n - H:] == -1).all()          # jendela masa depan belum lengkap
    assert lab[n - H - 1] >= 0                 # jendela lengkap -> berlabel


def test_label_ignores_data_beyond_horizon():
    cfg = Config()
    df = synthetic(60)
    full = triple_barrier_labels(df, average_true_range(df), cfg)
    m = len(df) - 300
    cut = df.iloc[:m].reset_index(drop=True)
    part = triple_barrier_labels(cut, average_true_range(cut), cfg)
    np.testing.assert_array_equal(full[: m - cfg.horizon], part[: m - cfg.horizon])


# ============================================================ look-ahead
def test_features_have_no_lookahead():
    """Fitur di candle t harus identik walau data sesudah t dibuang."""
    cfg = Config()
    df = synthetic(125)
    cut = df.iloc[:-500].reset_index(drop=True)
    f_full, cols = build_features(df, cfg, keep_unlabeled=True)
    f_cut, _ = build_features(cut, cfg, keep_unlabeled=True)
    # fitur kausal bisa dihitung sampai candle TERAKHIR (yang dipakai sinyal live);
    # fitur yang butuh masa depan akan NaN di ujung dan barisnya hilang
    assert f_cut["timestamp"].iloc[-1] == cut["timestamp"].iloc[-1]
    common = f_cut["timestamp"]
    a = f_full.set_index("timestamp").loc[common, cols].to_numpy()
    b = f_cut.set_index("timestamp").loc[common, cols].to_numpy()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9, equal_nan=True)


# ============================================================== backtest
def test_long_take_profit_math_and_next_open_entry():
    pred = frame([SIGNAL_BUY,
                  {"open": 100, "high": 103.5, "low": 99.5, "close": 103},
                  {"close": 103}])
    bt = Backtester(plain_cfg()).run(pred)
    t = bt.trades[0]
    assert t.entry_time == str(pred["timestamp"][1])     # eksekusi di open berikutnya
    assert t.exit_reason == "TAKE_PROFIT"
    assert t.entry_price == 100 and t.exit_price == 103
    assert t.net_pnl == pytest.approx(300.0)              # qty 100 x (103-100)


def test_stop_loss_wins_when_both_hit_same_candle():
    pred = frame([SIGNAL_BUY, {"open": 100, "high": 104, "low": 97.5, "close": 100}])
    t = Backtester(plain_cfg()).run(pred).trades[0]
    assert t.exit_reason == "STOP_LOSS" and t.exit_price == 98


def test_gap_through_stop_fills_at_open():
    pred = frame([SIGNAL_BUY,
                  {"open": 100, "high": 100.5, "low": 99.5, "close": 100},
                  {"open": 95, "high": 96, "low": 94, "close": 95}])
    t = Backtester(plain_cfg()).run(pred).trades[0]
    assert t.exit_reason == "STOP_LOSS" and t.exit_price == 95


def test_stop_distance_uses_signal_candle_atr():
    """ATR candle entry belum diketahui saat keputusan -> tidak boleh dipakai."""
    pred = frame([{**SIGNAL_BUY, "atr": 1.0},
                  {"open": 100, "high": 100.5, "low": 99.5, "close": 100, "atr": 50.0}])
    t = Backtester(plain_cfg()).run(pred).trades[0]
    assert t.stop_loss == 98.0


def test_fees_and_slippage_are_charged_both_sides():
    pred = frame([SIGNAL_BUY,
                  {"open": 100, "high": 103.5, "low": 99.5, "close": 103},
                  {"close": 103}])
    t = Backtester(plain_cfg(fee_rate=0.001)).run(pred).trades[0]
    assert t.net_pnl == pytest.approx(300 - 10.0 - 10.3)


def test_risk_sizing_loses_exactly_risk_pct_at_stop():
    pred = frame([SIGNAL_BUY, {"open": 100, "high": 100.5, "low": 97, "close": 97}])
    cfg = plain_cfg(sizing="risk", risk_pct=0.01, max_notional=10.0)
    t = Backtester(cfg).run(pred).trades[0]
    assert t.net_pnl == pytest.approx(-100.0)             # 1% dari 10.000
    assert t.r_multiple == pytest.approx(-1.0)


def test_cooldown_after_stop_loss():
    bars = [SIGNAL_BUY, {"open": 100, "high": 100, "low": 97, "close": 97, "p_long": 0.9}]
    bars += [{"close": 97, "p_long": 0.9}] * 6
    pred = frame(bars)
    bt = Backtester(plain_cfg(cooldown_bars=3)).run(pred)
    assert bt.trades[0].exit_reason == "STOP_LOSS"
    assert bt.trades[1].entry_time == str(pred["timestamp"][5])   # SL di 1, sinyal lagi di 4


def test_trend_filter_blocks_counter_trend_long():
    pred = frame([{**SIGNAL_BUY, "trend_ema": 200.0}, {"close": 100, "trend_ema": 200.0}])
    assert not Backtester(plain_cfg(trend_filter=True)).run(pred).trades


def test_decide_respects_min_edge_and_no_trade_threshold():
    cfg = plain_cfg(min_edge=0.05)
    row = pd.Series({"p_long": 0.55, "p_short": 0.52, "close": 1.0})
    assert decide(row, cfg) is None
    row = pd.Series({"p_long": 0.99, "p_short": 0.0, "close": 1.0, "threshold": NO_TRADE})
    assert decide(row, cfg) is None


def test_stats_are_valid_json_even_with_infinite_profit_factor(tmp_path):
    pred = frame([SIGNAL_BUY,
                  {"open": 100, "high": 103.5, "low": 99.5, "close": 103},
                  {"close": 103}])
    stats, _, _ = compute_stats(Backtester(plain_cfg()).run(pred), pred)
    assert stats["profit_factor"] == float("inf")          # tidak ada transaksi rugi
    dump_json(tmp_path / "s.json", stats)
    assert json.loads((tmp_path / "s.json").read_text())["profit_factor"] is None
    assert json_safe({"a": float("nan"), "b": [np.float64(1.5)]}) == {"a": None, "b": [1.5]}


# ========================================================== walk-forward
def test_walk_forward_folds_are_purged_and_contiguous():
    cfg = Config(n_folds=4)
    n = 20_000
    folds = make_folds(n, cfg)
    H = cfg.horizon
    for f in folds:
        assert f.train_end + H <= f.val_start           # label train tak masuk val
        assert f.val_end + H <= f.test_start            # label val tak masuk test
        assert f.train_start <= f.train_end <= f.val_start < f.val_end <= f.test_start
    for a, b in zip(folds, folds[1:]):
        assert a.test_end == b.test_start               # blok test bersambung
    assert folds[-1].test_end == n


# ============================================================ data clean
def test_clean_ohlcv_fills_gaps_repairs_candles_and_drops_forming():
    now = pd.Timestamp("2026-01-01 10:30", tz="UTC")
    ts = pd.date_range("2026-01-01 00:00", "2026-01-01 10:00", freq="h", tz="UTC")
    df = pd.DataFrame({"timestamp": ts, "open": 100.0, "high": 101.0,
                       "low": 99.0, "close": 100.0, "volume": 5.0})
    df.loc[3, ["open", "high", "low", "close", "volume"]] = [100.0, 105.0, 95.0, 102.0, 0.0]
    df.loc[5, "high"] = 98.0                          # candle tidak konsisten
    df = df.drop(index=7)                             # candle hilang
    out = clean_ohlcv(df, "1h", verbose=False, now=now)
    assert out["timestamp"].iloc[-1] == pd.Timestamp("2026-01-01 09:00", tz="UTC")
    assert out["timestamp"].diff().dropna().eq(pd.Timedelta("1h")).all()
    assert (out["volume"] == 0).sum() == 2            # volume 0 asli + candle isian
    row3 = out[out["timestamp"] == ts[3]].iloc[0]     # volume 0 tetap candle asli,
    assert (row3["high"], row3["low"], row3["close"]) == (105.0, 95.0, 102.0)  # bukan isian
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all()
    assert (out["low"] <= out[["open", "close"]].min(axis=1)).all()


def test_synthetic_candles_are_valid():
    s = fetch_synthetic("1h", 30)
    assert (s["high"] >= s[["open", "close"]].max(axis=1)).all()
    assert (s["low"] <= s[["open", "close"]].min(axis=1)).all()


def test_cache_must_cover_requested_period_and_be_fresh(tmp_path):
    now = pd.Timestamp.now(tz="UTC").floor("h")
    ts = pd.date_range(now - pd.Timedelta(days=10), now - pd.Timedelta(hours=1),
                       freq="h", tz="UTC")
    cache = tmp_path / "c.csv"
    pd.DataFrame({"timestamp": ts, "close": 1.0}).to_csv(cache, index=False)
    assert _cache_usable(cache, Config(history_days=5), verbose=False)
    assert not _cache_usable(cache, Config(history_days=30), verbose=False)
    pd.DataFrame({"timestamp": ts - pd.Timedelta(days=3), "close": 1.0}).to_csv(cache, index=False)
    assert not _cache_usable(cache, Config(history_days=5), verbose=False)


# ================================================================ drift
def test_psi_is_zero_for_identical_discrete_feature_and_flags_shift():
    hours = np.tile(np.arange(24), 200)
    vals = np.sin(2 * np.pi * hours / 24)
    edges = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
    props = _bin_props(edges, vals)
    assert psi(list(edges), vals, props) == pytest.approx(0.0, abs=1e-9)
    assert psi(list(edges), vals + 0.6, props) > 0.25


# ================================================================ model
def test_ensemble_save_load_roundtrip(tmp_path):
    from model_building.model_dnn import DNNEnsemble
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 12)).astype("float32")
    y = rng.integers(0, 3, size=300)
    cfg = Config(backend="sklearn", arch="mlp", ensemble=2, epochs=5,
                 hidden_units=(8,), patience=2)
    m = DNNEnsemble(cfg, 12, backend="sklearn", arch="mlp").fit(X, y)
    m.save(tmp_path)
    m2 = DNNEnsemble.load(tmp_path, cfg)
    assert len(m2.members) == 2
    np.testing.assert_allclose(m.predict_proba(X), m2.predict_proba(X))


# ====================================================== model tersimpan
def test_saved_fold_models_reproduce_training_predictions(tmp_path):
    """Model yang dimuat dari disk harus memberi prediksi identik dengan saat training."""
    from develop.deployment import predict_folds, verify_against_training
    from model_building.walk_forward import run_walk_forward

    cfg = Config(backend="sklearn", arch="mlp", ensemble=1, epochs=3, hidden_units=(8,),
                 n_folds=2, lookback=8, horizon=6, patience=2)
    df_raw = synthetic(120)
    df_feat, cols = build_features(df_raw, cfg)
    cfg.feature_cols = cols
    oos, info = run_walk_forward(df_feat, cols, cfg, verbose=False, save_dir=tmp_path / "folds")
    oos.to_csv(tmp_path / "wf_predictions.csv", index=False)

    for k in (1, 2):
        d = tmp_path / "folds" / f"fold_{k}"
        assert (d / "scaler.joblib").exists() and (d / "fold.json").exists()
        assert (d / "ensemble_meta.json").exists()

    pred = predict_folds({"cfg": cfg, "run_dir": tmp_path}, df_raw, verbose=False)
    chk = verify_against_training(pred, tmp_path)
    assert chk["n"] == len(oos)
    assert chk["max_abs_diff"] < 1e-9
    np.testing.assert_array_equal(pred["threshold"].to_numpy(), oos["threshold"].to_numpy())


def test_registry_resolves_explicit_run_and_legacy_layout(tmp_path):
    from shared.registry import final_dir, resolve
    run = tmp_path / "run_a"
    (run / "final").mkdir(parents=True)
    Config().save(run / "config.json")
    assert resolve(run) == run.resolve()
    assert final_dir(run) == run / "final"
    legacy = tmp_path / "artifacts_lama"
    legacy.mkdir()
    Config().save(legacy / "config.json")
    assert final_dir(legacy) == legacy                 # format lama: model di root
    with pytest.raises(FileNotFoundError):
        resolve(tmp_path / "tidak_ada")


# ============================================================== timeframe
@pytest.mark.parametrize("alias,expect", [("1h", "1h"), ("4H", "4h"), ("1D", "1d"),
                                          ("1W", "1w"), ("1M", "1M"), ("1mo", "1M")])
def test_timeframe_aliases(alias, expect):
    cfg = Config.for_timeframe(alias)
    assert cfg.interval == expect
    assert cfg.max_hold_bars == cfg.horizon           # batas posisi = horizon label


def test_one_minute_is_rejected_not_confused_with_month():
    with pytest.raises(ValueError, match="1M"):
        Config.for_timeframe("1m")


def test_cli_override_beats_profile_and_none_is_ignored():
    from shared.config import PROFILES
    cfg = Config.for_timeframe("1D", lookback=12, horizon=None)
    assert cfg.lookback == 12 and cfg.horizon == PROFILES["1d"]["horizon"]


@pytest.mark.parametrize("tf,check", [
    ("4h", lambda ts: set(ts.dt.hour) <= {0, 4, 8, 12, 16, 20}),
    ("1d", lambda ts: (ts.dt.hour == 0).all()),
    ("1w", lambda ts: (ts.dt.dayofweek == 0).all()),
    ("1M", lambda ts: (ts.dt.day == 1).all()),
])
def test_minute_resample_matches_exchange_candle_boundaries(tf, check):
    from model_building.data_collection import resample_minutes
    idx = pd.date_range("2025-01-01 05:37", "2025-05-20 13:11", freq="min", tz="UTC")
    m = pd.DataFrame({"timestamp": idx.astype("int64") // 10**9, "open": 1.0, "high": 2.0,
                      "low": 0.5, "close": 1.5, "volume": 1.0}, index=idx)
    out = resample_minutes(m, tf)
    ts = out["timestamp"]
    assert check(ts)
    # candle pertama & terakhir yang terpotong (data mulai/akhir di tengah candle) dibuang
    assert ts.iloc[0] >= idx[0] and ts.iloc[-1] + interval_offset(tf) <= idx[-1] + pd.Timedelta("1min")


def test_clean_ohlcv_monthly_drops_forming_month_and_fills_gap():
    ts = pd.date_range("2025-01-01", "2025-12-01", freq="MS", tz="UTC")
    df = pd.DataFrame({"timestamp": ts, "open": 1.0, "high": 1.1, "low": 0.9,
                       "close": 1.0, "volume": 1.0}).drop(index=4)
    out = clean_ohlcv(df, "1M", verbose=False, now=pd.Timestamp("2025-12-15", tz="UTC"))
    assert out["timestamp"].iloc[-1] == pd.Timestamp("2025-11-01", tz="UTC")
    assert len(out) == 11 and (out["timestamp"].dt.day == 1).all()


@pytest.mark.parametrize("tf,days", [("4h", 500), ("1d", 2500), ("1w", 4000), ("1M", 9000)])
def test_features_have_no_lookahead_on_every_timeframe(tf, days):
    cfg = Config.for_timeframe(tf)
    df = clean_ohlcv(fetch_synthetic(tf, days), tf, verbose=False)
    cut = df.iloc[:-cfg.lookback].reset_index(drop=True)
    f_full, cols = build_features(df, cfg, keep_unlabeled=True)
    f_cut, _ = build_features(cut, cfg, keep_unlabeled=True)
    assert len(f_cut) > 0 and f_cut["timestamp"].iloc[-1] == cut["timestamp"].iloc[-1]
    common = f_cut["timestamp"]
    a = f_full.set_index("timestamp").loc[common, cols].to_numpy()
    b = f_cut.set_index("timestamp").loc[common, cols].to_numpy()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9, equal_nan=True)


def test_monthly_8_years_is_rejected_with_clear_message():
    cfg = Config.for_timeframe("1M")
    with pytest.raises(ValueError, match="--years"):
        make_folds(96 - cfg.windows["warmup"], cfg)
