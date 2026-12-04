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
from shared.config import Config, dump_json, json_safe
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


# ================================================================ 1 jam
def test_minute_resample_drops_partial_first_and_last_hour():
    from model_building.data_collection import resample_minutes
    idx = pd.date_range("2025-01-01 05:37", "2025-01-02 13:11", freq="min", tz="UTC")
    m = pd.DataFrame({"timestamp": idx.astype("int64") // 10**9, "open": 1.0, "high": 2.0,
                      "low": 0.5, "close": 1.5, "volume": 1.0}, index=idx)
    out = resample_minutes(m)
    assert out["timestamp"].iloc[0] == pd.Timestamp("2025-01-01 06:00", tz="UTC")
    assert out["timestamp"].iloc[-1] == pd.Timestamp("2025-01-02 12:00", tz="UTC")
    assert out["timestamp"].diff().dropna().eq(pd.Timedelta("1h")).all()


def test_only_one_hour_timeframe_is_supported():
    from model_building.data_collection import collect
    with pytest.raises(ValueError, match="1 jam"):
        collect(Config(interval="4h", source="synthetic"), verbose=False)


def test_default_history_is_eight_years():
    assert Config().history_days == 2922 and Config().interval == "1h"


# ============================================================ arsitektur
def _has_tf():
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_tf(), reason="TensorFlow tidak terpasang")
@pytest.mark.parametrize("arch", ["mlp", "cnn", "lstm", "gru", "bilstm", "cnn_lstm",
                                  "cnn_bigru", "tcn", "transformer"])
def test_every_architecture_trains_saves_and_reloads_identically(arch, tmp_path):
    from model_building.model_dnn import DNNModel, needs_sequence
    cfg = Config(epochs=1, patience=1, batch_size=32)
    rng = np.random.default_rng(0)
    T, F = 16, 6
    X = rng.normal(size=(96, T, F)).astype("float32")
    y = rng.integers(0, 3, 96)
    seq = needs_sequence(arch, "keras")
    Xi = X if seq else X.reshape(96, -1)
    m = DNNModel(cfg, T * F, backend="keras", arch=arch, seq_shape=(T, F) if seq else None)
    m.fit(Xi[:80], y[:80], Xi[80:], y[80:], verbose=False)
    p = m.predict_proba(Xi)
    assert p.shape == (96, 3)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-5)
    m.save(tmp_path)
    np.testing.assert_allclose(DNNModel.load(tmp_path, cfg).predict_proba(Xi), p, atol=1e-6)
    assert m.count_params() > 0


def test_unknown_architecture_is_rejected():
    from model_building.model_dnn import DNNModel
    with pytest.raises(ValueError, match="tidak dikenal"):
        DNNModel(Config(), 10, backend="sklearn", arch="resnet")


def test_compare_summary_ranks_by_sharpe_and_writes_files(tmp_path):
    from model_building.compare_models import load_rows, write_table
    base = {"deskripsi": "-", "parameter": 1000, "waktu_menit": 1.0,
            "balanced_accuracy": 0.4, "roc_auc": 0.6, "log_loss": 1.0,
            "edge_sinyal_pct": 0.1, "roi_tahunan_pct": 1.0, "max_drawdown_pct": -5.0,
            "posisi": 10, "win_rate_pct": 50.0, "profit_factor": 1.1, "sqn": 0.5,
            "fold_untung": "1/2", "fold_aktif": 2, "buy_hold_pct": -3.0,
            "periode": "2025-01-01 -> 2025-06-01", "ensemble": 1, "seed": 42, "run": "x"}
    for arch, sharpe, roi in (("lstm", 0.2, 1.0), ("tcn", 1.5, 6.0), ("mlp", -0.3, -2.0)):
        dump_json(tmp_path / f"{arch}.json", {**base, "arsitektur": arch,
                                              "sharpe": sharpe, "roi_pct": roi})
    dump_json(tmp_path / "pengaturan.json", {"seed": 42})   # bukan hasil arsitektur
    df = load_rows(tmp_path)
    assert list(df["arsitektur"]) == ["mlp", "lstm", "tcn"]  # urutan registry
    write_table(df, tmp_path)
    md = (tmp_path / "perbandingan.md").read_text()
    assert md.index("| tcn |") < md.index("| lstm |") < md.index("| mlp |")
    assert (tmp_path / "perbandingan.csv").exists()


def test_download_is_atomic_and_cleans_partial_file(tmp_path, monkeypatch):
    """_download menulis ke .part lalu rename; unduhan gagal tidak meninggalkan file."""
    from model_building import data_collection as dc

    class Resp:
        def __init__(self, chunks, fail=False):
            self.chunks, self.fail = chunks, fail
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, chunk_size):
            for c in self.chunks:
                yield c
            if self.fail:
                raise ConnectionError("putus")

    dest = tmp_path / "x.csv.gz"
    monkeypatch.setattr(dc.requests, "get", lambda *a, **k: Resp([b"ab", b"cd"]))
    dc._download("https://contoh/x", str(dest))
    assert dest.read_bytes() == b"abcd" and not list(tmp_path.glob("*.part"))

    dest2 = tmp_path / "y.csv.gz"
    monkeypatch.setattr(dc.requests, "get", lambda *a, **k: Resp([b"ab"], fail=True))
    with pytest.raises(ConnectionError):
        dc._download("https://contoh/y", str(dest2))
    assert not dest2.exists() and not list(tmp_path.glob("*.part"))


def test_aggregate_across_seeds_ranks_by_mean_and_rejects_mismatch(tmp_path, monkeypatch):
    from model_building import compare_models as cm
    monkeypatch.setattr(cm, "COMPARE_DIR", tmp_path)
    base = {"deskripsi": "-", "parameter": 1000, "waktu_menit": 1.0,
            "balanced_accuracy": 0.4, "roc_auc": 0.6, "log_loss": 1.0,
            "edge_sinyal_pct": 0.1, "roi_tahunan_pct": 1.0, "max_drawdown_pct": -5.0,
            "posisi": 10, "win_rate_pct": 50.0, "profit_factor": 1.1, "sqn": 0.5,
            "fold_untung": "1/2", "fold_aktif": 2, "buy_hold_pct": -3.0,
            "periode": "2025-01-01 -> 2025-06-01", "ensemble": 1, "run": "x"}
    # gru menang di seed 1 tetapi kalah rata-rata dari tcn
    res = {1: {"gru": (3.0, 2.0), "tcn": (2.0, 1.5)},
           2: {"gru": (-4.0, -1.0), "tcn": (1.0, 0.8)}}
    for seed, archs in res.items():
        d = tmp_path / f"s{seed}"
        d.mkdir()
        dump_json(d / "pengaturan.json", {"source": "x", "n_candle": 100, "seed": seed})
        for arch, (roi, sh) in archs.items():
            dump_json(d / f"{arch}.json", {**base, "arsitektur": arch, "seed": seed,
                                           "roi_pct": roi, "sharpe": sh})
    out = cm.aggregate(["s1", "s2"], tmp_path / "gab")
    assert list(out["arsitektur"]) == ["tcn", "gru"]
    g = out.set_index("arsitektur")
    assert g.loc["gru", "roi_rata_pct"] == -0.5 and g.loc["gru", "seed_untung"] == 1
    assert g.loc["tcn", "seed_untung"] == 2 and g.loc["tcn", "sharpe_rata"] == 1.15
    assert (tmp_path / "gab" / "gabungan.md").exists()
    assert "Uji permutasi" in (tmp_path / "gab" / "gabungan.md").read_text()

    dump_json(tmp_path / "s2" / "pengaturan.json", {"source": "x", "n_candle": 99, "seed": 2})
    with pytest.raises(SystemExit, match="berbeda selain seed"):
        cm.aggregate(["s1", "s2"], tmp_path / "gab2")


def test_permutation_test_separates_real_edge_from_noise():
    from model_building.compare_models import permutation_test
    rng = np.random.default_rng(1)
    rows = [{"arsitektur": a, "roi_pct": rng.normal(0, 5), "sharpe": rng.normal(0, 0.5)}
            for a in "abcdefghi" for _ in range(3)]
    noise = permutation_test(pd.DataFrame(rows), n_perm=4000)
    assert noise["p_sharpe"] > 0.05                # semua setara -> pemenang kebetulan
    for r in rows:
        if r["arsitektur"] == "c":                 # satu arsitektur benar-benar lebih baik
            r["roi_pct"] += 25
            r["sharpe"] += 2.5
    real = permutation_test(pd.DataFrame(rows), n_perm=4000)
    assert real["best_arch"] == "c" and real["p_sharpe"] < 0.01


def test_data_from_reuses_snapshot_of_another_tag(tmp_path, monkeypatch):
    """Seed berbeda harus memakai candle yang persis sama dengan tag sumbernya."""
    import sys
    from model_building import compare_models as cm
    monkeypatch.setattr(cm, "COMPARE_DIR", tmp_path)
    src = tmp_path / "a"
    src.mkdir()
    ts = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    pd.DataFrame({"timestamp": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                  "volume": 1.0}).to_csv(src / "data.csv.gz", index=False)
    dump_json(src / "pengaturan.json", {"data_start": str(ts[0]), "data_end": str(ts[-1]),
                                        "n_candle": 5, "seed": 42})
    seen = {}

    class Stop(Exception):
        pass

    def fake_features(df, cfg):          # hentikan main() tepat setelah data dimuat
        seen["df"] = df
        raise Stop

    monkeypatch.setattr(cm, "collect", lambda *a, **k: pytest.fail("tidak boleh unduh"))
    monkeypatch.setattr(cm, "build_features", fake_features)
    monkeypatch.setattr(sys, "argv", ["x", "--tag", "b", "--seed", "7", "--data-from", "a",
                                      "--archs", "mlp"])
    with pytest.raises(Stop):
        cm.main()
    assert len(seen["df"]) == 5 and seen["df"]["timestamp"].iloc[-1] == ts[-1]
    s = json.loads((tmp_path / "b" / "pengaturan.json").read_text())
    assert s["n_candle"] == 5 and s["seed"] == 7
