"""
===============================================================================
 PERBANDINGAN ARSITEKTUR DEEP LEARNING
===============================================================================
Melatih beberapa arsitektur dengan kondisi yang IDENTIK, lalu membandingkan
hasilnya. Yang sama untuk semua arsitektur:

    * data (sumber, periode), 50 fitur, label triple-barrier
    * fold walk-forward, purge, scaler per fold
    * seed, ensemble, epoch, early stopping
    * kalibrasi threshold di validasi tiap fold
    * mesin backtest (fee, slippage, stop loss, ukuran posisi, filter tren)

Satu-satunya yang berbeda: jaringan saraf yang membaca window 48 candle.

Setiap arsitektur disimpan sebagai run di models/ (tidak mengganti
models/LATEST), sehingga bisa disimulasikan ulang:
    python develop/simulate_trading.py --model <nama_run>

Pemakaian
---------
    python model_building/compare_models.py                        # 9 arsitektur
    python model_building/compare_models.py --archs lstm gru tcn   # sebagian
    python model_building/compare_models.py --ensemble 3 --with-final
    python model_building/compare_models.py --summary-only --tag <tag>
    python model_building/compare_models.py --aggregate tagA tagB tagC --tag gabungan

Run dengan --tag yang sama menambah hasil ke perbandingan yang sama, jadi
arsitektur bisa dilatih bertahap (mis. satu per malam). Datanya dikunci ke
snapshot pertama tag tersebut.

Satu seed tidak cukup untuk memeringkat arsitektur: ulangi dengan --seed lain
(tag baru), lalu --aggregate untuk rata-rata, minimum, dan maksimum per seed.

Keluaran (reports/compare/<tag>/):
    perbandingan.csv, perbandingan.md       tabel lengkap
    perbandingan_roi_sharpe.png             ROI & Sharpe per arsitektur
    perbandingan_ekuitas.png                kurva ekuitas tiap arsitektur
    <arch>.json, <arch>_ekuitas.csv         hasil per arsitektur
    data.csv.gz, pengaturan.json            snapshot data & pengaturan yang dikunci
Keluaran --aggregate: gabungan.md/.csv, semua_run.csv, gabungan_roi_sharpe.png
===============================================================================
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import copy
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from shared import viz
from shared.backtest import Backtester, compute_stats
from shared.config import REPORT_DIR, Config, dump_json
from shared.registry import new_run_dir, write_manifest
from model_building.data_collection import collect
from model_building.features import build_features, prepare_fold
from model_building.model_dnn import (ARCHITECTURES, DNNEnsemble, DNNModel,
                                      needs_sequence, resolve_backend)
from model_building.train_model import evaluate_predictions
from model_building.walk_forward import (NO_TRADE, full_fold, run_walk_forward,
                                         summarize_folds)

COMPARE_DIR = REPORT_DIR / "compare"


# ======================================================================
def param_count(cfg: Config, n_features: int) -> int:
    """Jumlah parameter satu model untuk arsitektur cfg.arch."""
    backend = resolve_backend(cfg.backend)
    seq = needs_sequence(cfg.arch, backend)
    m = DNNModel(cfg, cfg.lookback * n_features, backend=backend,
                 seq_shape=(cfg.lookback, n_features) if seq else None)
    if backend != "keras":
        return 0
    return int(m._build_keras().count_params())


def train_one(arch: str, base_cfg: Config, df_raw: pd.DataFrame, df_feat: pd.DataFrame,
              feature_cols: list[str], out_dir: Path, with_final: bool) -> dict:
    """Walk-forward satu arsitektur, simpan run-nya, kembalikan ringkasan."""
    cfg = copy.deepcopy(base_cfg)
    cfg.arch = arch
    backend = resolve_backend(cfg.backend)
    run_dir = new_run_dir(cfg)

    print(f"\n{'=' * 72}\n {arch.upper()} — {ARCHITECTURES[arch]}\n{'=' * 72}")
    t0 = time.time()
    try:
        oos, info = run_walk_forward(df_feat, feature_cols, cfg, verbose=True,
                                     save_dir=run_dir / "folds")
    except Exception:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    oos.to_csv(run_dir / "wf_predictions.csv", index=False)
    summary = summarize_folds(info)
    thr = summary["threshold_median"]
    cfg.prob_threshold = thr if thr < NO_TRADE else NO_TRADE

    if with_final:
        sequence = needs_sequence(arch, backend)
        ds = prepare_fold(df_feat, feature_cols, cfg, full_fold(len(df_feat), cfg),
                          sequence=sequence)
        model = DNNEnsemble(cfg, ds.input_dim, backend=backend,
                            seq_shape=ds.X_train.shape[1:] if sequence else None)
        model.fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val, verbose=False)
        model.save(run_dir / "final")
        joblib.dump(ds.scaler, run_dir / "final" / "scaler.joblib")
    else:
        shutil.rmtree(run_dir / "final", ignore_errors=True)
    minutes = (time.time() - t0) / 60

    # --- evaluasi: klasifikasi + trading pada prediksi out-of-sample
    cls = evaluate_predictions(oos, f"{arch} OOS")
    proba = oos[["p_short", "p_flat", "p_long"]].to_numpy()
    ll = float(log_loss(oos["label"].astype(int), np.clip(proba, 1e-7, 1), labels=[0, 1, 2]))
    bt = Backtester(cfg).run(oos)
    stats, trades, curve = compute_stats(bt, oos)
    curve[["timestamp", "price", "equity"]].to_csv(out_dir / f"{arch}_ekuitas.csv", index=False)

    cfg.save(run_dir / "config.json")
    dump_json(run_dir / "metrics.json", {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arch": arch, "backend": backend, "validation_scheme": "walkforward",
        "walkforward_summary": summary, "walkforward_folds": info,
        "test": {k: v for k, v in cls.items() if k != "report"},
        "test_start_timestamp": str(oos["timestamp"].iloc[0]),
        "compare_tag": out_dir.name,
    })
    write_manifest(run_dir, {
        "run_id": run_dir.name, "symbol": cfg.symbol, "interval": cfg.interval,
        "source": cfg.source, "data_start": str(df_raw["timestamp"].iloc[0]),
        "data_end": str(df_raw["timestamp"].iloc[-1]), "arch": arch,
        "backend": backend, "ensemble": cfg.ensemble, "lookback": cfg.lookback,
        "n_features": len(feature_cols), "validation_scheme": "walkforward",
        "walkforward_summary": summary,
        "folds": [{k: r[k] for k in ("fold", "test_mulai", "test_akhir", "threshold",
                                     "test_trades", "test_roi_pct", "test_sharpe",
                                     "test_max_dd_pct", "buy_hold_pct")} for r in info],
        "final": ({"threshold_live": cfg.prob_threshold,
                   "trained_until": str(df_feat["timestamp"].iloc[-1])}
                  if with_final else None),
        "compare_tag": out_dir.name,
    })

    row = {
        "arsitektur": arch,
        "deskripsi": ARCHITECTURES[arch],
        "parameter": param_count(cfg, len(feature_cols)),
        "waktu_menit": round(minutes, 1),
        "balanced_accuracy": round(cls["balanced_accuracy"], 4),
        "roc_auc": round(cls["roc_auc_ovr"], 4),
        "log_loss": round(ll, 4),
        "edge_sinyal_pct": round(cls["signal_edge_pct"], 4),
        "roi_pct": stats["roi_pct"],
        "roi_tahunan_pct": stats["roi_tahunan_pct"],
        "sharpe": stats["sharpe_ratio"],
        "max_drawdown_pct": stats["max_drawdown_pct"],
        "posisi": stats.get("total_posisi", 0),
        "win_rate_pct": stats.get("win_rate_pct", 0.0),
        "profit_factor": stats.get("profit_factor"),
        "sqn": stats.get("sqn", 0.0),
        "fold_untung": f"{summary['fold_profit']}/{summary['n_folds']}",
        "fold_aktif": summary["fold_trading_aktif"],
        "buy_hold_pct": stats["buy_hold_return_pct"],
        "periode": f"{stats['periode_mulai'][:10]} -> {stats['periode_akhir'][:10]}",
        "ensemble": cfg.ensemble, "seed": cfg.random_state,
        "run": run_dir.name,
    }
    dump_json(out_dir / f"{arch}.json", row)
    print(f"\n   {arch}: ROI {row['roi_pct']:+.2f}% | Sharpe {row['sharpe']:.2f} | "
          f"MDD {row['max_drawdown_pct']:.2f}% | {row['posisi']} posisi | "
          f"balanced acc {row['balanced_accuracy']:.4f} | {row['waktu_menit']} menit")
    print(f"   run tersimpan: models/{run_dir.name}")
    return row


# ======================================================================
# Ringkasan
# ======================================================================
def load_rows(out_dir: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(out_dir.glob("*.json")) if p.stem in ARCHITECTURES]
    if not rows:
        return pd.DataFrame()
    order = list(ARCHITECTURES)
    df = pd.DataFrame(rows)
    df["_o"] = df["arsitektur"].map(order.index)
    return df.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def _fmt(v, spec):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def write_table(df: pd.DataFrame, out_dir: Path) -> None:
    df.to_csv(out_dir / "perbandingan.csv", index=False)
    ranked = df.sort_values("sharpe", ascending=False)
    lines = [
        f"# Perbandingan arsitektur deep learning — {out_dir.name}",
        "",
        f"Periode out-of-sample: {df['periode'].iloc[0]} · ensemble {df['ensemble'].iloc[0]} "
        f"· seed {df['seed'].iloc[0]} · buy & hold {df['buy_hold_pct'].iloc[0]:+.2f}%",
        "",
        "| Arsitektur | Parameter | ROI | ROI/tahun | Sharpe | Max DD | Posisi | Profit factor "
        "| SQN | Fold untung | Balanced acc | AUC | Edge sinyal | Waktu |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in ranked.iterrows():
        lines.append(
            f"| {r['arsitektur']} | {r['parameter']:,} | {r['roi_pct']:+.2f}% "
            f"| {r['roi_tahunan_pct']:+.2f}% | {r['sharpe']:.2f} | {r['max_drawdown_pct']:.2f}% "
            f"| {r['posisi']} | {_fmt(r['profit_factor'], '.2f')} | {r['sqn']:.2f} "
            f"| {r['fold_untung']} | {r['balanced_accuracy']:.4f} | {r['roc_auc']:.4f} "
            f"| {r['edge_sinyal_pct']:+.3f}% | {r['waktu_menit']} mnt |")
    (out_dir / "perbandingan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_table(df: pd.DataFrame) -> None:
    ranked = df.sort_values("sharpe", ascending=False)
    print(f"\n{'=' * 104}\n PERBANDINGAN ARSITEKTUR — diurutkan menurut Sharpe Ratio\n{'=' * 104}")
    print(f" periode out-of-sample {df['periode'].iloc[0]} | buy & hold "
          f"{df['buy_hold_pct'].iloc[0]:+.2f}%")
    print(f"\n {'arsitektur':<12}{'param':>9}{'ROI':>9}{'Sharpe':>8}{'MaxDD':>9}{'posisi':>8}"
          f"{'PF':>6}{'SQN':>7}{'fold+':>7}{'bal.acc':>9}{'AUC':>8}{'edge':>9}{'menit':>7}")
    for _, r in ranked.iterrows():
        print(f" {r['arsitektur']:<12}{r['parameter']:>9,}{r['roi_pct']:>+8.2f}%"
              f"{r['sharpe']:>8.2f}{r['max_drawdown_pct']:>8.2f}%{r['posisi']:>8}"
              f"{_fmt(r['profit_factor'], '.2f'):>6}{r['sqn']:>7.2f}{r['fold_untung']:>7}"
              f"{r['balanced_accuracy']:>9.4f}{r['roc_auc']:>8.4f}"
              f"{r['edge_sinyal_pct']:>+8.3f}%{r['waktu_menit']:>7}")


def plot_roi_sharpe(df: pd.DataFrame, path: Path) -> None:
    """Dua panel berdampingan (kategori sama): ROI dan Sharpe per arsitektur."""
    import matplotlib.pyplot as plt
    d = df.sort_values("sharpe").reset_index(drop=True)
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * len(d) + 1.8), sharey=True,
                             facecolor=viz.SURFACE, dpi=130)
    for ax, col, title, unit in ((axes[0], "roi_pct", "ROI out-of-sample", "%"),
                                 (axes[1], "sharpe", "Sharpe Ratio", "")):
        vals = np.nan_to_num(d[col].to_numpy(dtype=float))
        ax.barh(y, vals, color=viz.S1, height=0.6)
        ax.axvline(0, color=viz.NEUTRAL, linewidth=1)
        for yi, v in zip(y, vals):
            # offset dalam point (bukan satuan data) agar aman saat semua nilai 0
            ax.annotate(f"{v:+.2f}{unit}" if unit else f"{v:.2f}", (v, yi),
                        xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        va="center", ha="left" if v >= 0 else "right",
                        fontsize=8.5, color=viz.TEXT)
        ref = [0.0, *vals]
        if col == "roi_pct":
            bh = float(d["buy_hold_pct"].iloc[0])
            ref.append(bh)
            ax.axvline(bh, color=viz.S2, linewidth=1.5, linestyle="--",
                       label=f"Buy & Hold {bh:+.2f}%")
            ax.legend(frameon=False, fontsize=8.5, labelcolor=viz.TEXT_2, loc="lower right")
        lo, hi = min(ref), max(ref)
        pad = max(hi - lo, 1.0) * 0.25          # rentang minimum 1 satuan
        ax.set_xlim(lo - pad, hi + pad)
        viz.style_axes(ax, title, unit or "", "")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, d["arsitektur"])
    viz.save(fig, path)


def plot_equity_grid(df: pd.DataFrame, out_dir: Path, path: Path) -> None:
    """Small multiples: kurva ekuitas tiap arsitektur vs buy & hold (skala sama)."""
    import matplotlib.pyplot as plt
    archs = df["arsitektur"].tolist()
    n = len(archs)
    cols = 3 if n > 4 else n
    rows = int(np.ceil(n / cols))
    curves = {}
    for a in archs:
        c = pd.read_csv(out_dir / f"{a}_ekuitas.csv", parse_dates=["timestamp"])
        curves[a] = c
    lo = min(min((c["equity"] / c["equity"].iloc[0] - 1).min() * 100,
                 (c["price"] / c["price"].iloc[0] - 1).min() * 100) for c in curves.values())
    hi = max(max((c["equity"] / c["equity"].iloc[0] - 1).max() * 100,
                 (c["price"] / c["price"].iloc[0] - 1).max() * 100) for c in curves.values())
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.9 * rows), sharex=True,
                             sharey=True, facecolor=viz.SURFACE, dpi=130, squeeze=False)
    for ax, a in zip(axes.flat, archs):
        c = curves[a]
        strat = c["equity"] / c["equity"].iloc[0] * 100 - 100
        bh = c["price"] / c["price"].iloc[0] * 100 - 100
        ax.plot(c["timestamp"], bh, color=viz.NEUTRAL, linewidth=1.0, label="Buy & Hold")
        ax.plot(c["timestamp"], strat, color=viz.S1, linewidth=1.8, label="Strategi")
        ax.axhline(0, color=viz.GRID, linewidth=1)
        ax.set_ylim(lo - 5, hi + 5)
        viz.style_axes(ax, f"{a}  ({strat.iloc[-1]:+.1f}%)", "", "")
        ax.title.set_fontsize(10)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7.5)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8, labelcolor=viz.TEXT_2, loc="upper left")
    fig.supylabel("return kumulatif (%)", color=viz.TEXT_2, fontsize=9)
    viz.save(fig, path)


def summarize(out_dir: Path) -> pd.DataFrame | None:
    df = load_rows(out_dir)
    if df.empty:
        print(f"Belum ada hasil di {out_dir}")
        return None
    write_table(df, out_dir)
    print_table(df)
    plot_roi_sharpe(df, out_dir / "perbandingan_roi_sharpe.png")
    plot_equity_grid(df, out_dir, out_dir / "perbandingan_ekuitas.png")
    print(f"\n Berkas: {out_dir}/perbandingan.md | .csv | perbandingan_roi_sharpe.png | "
          f"perbandingan_ekuitas.png")
    print(" Peringatan: satu run per arsitektur. Variasi antar-run (seed) bisa lebih "
          "besar daripada\n selisih antar arsitektur — ulangi dengan --seed lain "
          "sebelum menyimpulkan.")
    return df


# ======================================================================
# Gabungan beberapa seed
# ======================================================================
def aggregate(tags: list[str], out_dir: Path) -> pd.DataFrame:
    """
    Gabungkan beberapa perbandingan yang identik kecuali seed-nya. Satu run per
    arsitektur tidak cukup: variasi antar-seed sering lebih besar daripada
    selisih antar arsitektur, jadi peringkat memakai rata-rata seluruh seed.
    """
    frames, ref = [], None
    for tag in tags:
        d = COMPARE_DIR / tag
        s = json.loads((d / "pengaturan.json").read_text(encoding="utf-8"))
        key = {k: v for k, v in s.items() if k != "seed"}
        if ref is None:
            ref = key
        elif key != ref:
            diff = {k: (ref.get(k), key.get(k)) for k in set(ref) | set(key)
                    if ref.get(k) != key.get(k)}
            raise SystemExit(f"Tag {tag} berbeda selain seed: {diff}")
        df = load_rows(d)
        if df.empty:
            raise SystemExit(f"Belum ada hasil di {d}")
        frames.append(df.assign(tag=tag))
    allr = pd.concat(frames, ignore_index=True)
    n_tags = len(tags)
    g = allr.groupby("arsitektur", sort=False)
    out = pd.DataFrame({
        "seed_selesai": g.size(),
        "roi_rata_pct": g["roi_pct"].mean().round(2),
        "roi_min_pct": g["roi_pct"].min().round(2),
        "roi_max_pct": g["roi_pct"].max().round(2),
        "seed_untung": g["roi_pct"].apply(lambda s: int((s > 0).sum())),
        "sharpe_rata": g["sharpe"].mean().round(2),
        "sharpe_min": g["sharpe"].min().round(2),
        "sharpe_max": g["sharpe"].max().round(2),
        "max_dd_rata_pct": g["max_drawdown_pct"].mean().round(2),
        "posisi_rata": g["posisi"].mean().round(0).astype(int),
        "balanced_acc_rata": g["balanced_accuracy"].mean().round(4),
        "auc_rata": g["roc_auc"].mean().round(4),
        "edge_rata_pct": g["edge_sinyal_pct"].mean().round(4),
        "parameter": g["parameter"].first(),
        "menit_rata": g["waktu_menit"].mean().round(1),
    }).reset_index()
    out["buy_hold_pct"] = float(allr["buy_hold_pct"].iloc[0])
    out = out.sort_values("sharpe_rata", ascending=False).reset_index(drop=True)
    incomplete = out.loc[out["seed_selesai"] < n_tags, "arsitektur"].tolist()

    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "gabungan.csv", index=False)
    allr.to_csv(out_dir / "semua_run.csv", index=False)
    seeds = ", ".join(str(int(x)) for x in sorted(allr["seed"].unique()))
    lines = [
        f"# Perbandingan arsitektur — gabungan {n_tags} seed ({seeds})",
        "",
        f"Periode out-of-sample {allr['periode'].iloc[0]} · ensemble "
        f"{allr['ensemble'].iloc[0]} · buy & hold {out['buy_hold_pct'].iloc[0]:+.2f}% · "
        f"diurutkan menurut Sharpe rata-rata",
        "",
        "| Arsitektur | Parameter | ROI rata-rata | ROI min … maks | Seed untung "
        "| Sharpe rata-rata | Sharpe min … maks | Max DD rata-rata | Posisi | Balanced acc "
        "| AUC | Edge sinyal | Menit/run |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in out.iterrows():
        lines.append(
            f"| {r['arsitektur']} | {r['parameter']:,} | {r['roi_rata_pct']:+.2f}% "
            f"| {r['roi_min_pct']:+.2f}% … {r['roi_max_pct']:+.2f}% "
            f"| {r['seed_untung']}/{r['seed_selesai']} | {r['sharpe_rata']:.2f} "
            f"| {r['sharpe_min']:.2f} … {r['sharpe_max']:.2f} | {r['max_dd_rata_pct']:.2f}% "
            f"| {r['posisi_rata']} | {r['balanced_acc_rata']:.4f} | {r['auc_rata']:.4f} "
            f"| {r['edge_rata_pct']:+.3f}% | {r['menit_rata']} |")
    if incomplete:
        lines += ["", f"Belum lengkap untuk semua seed: {', '.join(incomplete)}"]
    test = permutation_test(allr) if not incomplete and n_tags >= 2 else None
    if test:
        lines += ["", "## Apakah selisihnya nyata atau kebetulan?", "",
                  f"Uji permutasi ({test['n_perm']:,} kali acak ulang label arsitektur "
                  f"pada {len(allr)} run):", "",
                  f"* Sharpe rata-rata terbaik {test['best_sharpe']:.2f} ({test['best_arch']}) "
                  f"— p = {test['p_sharpe']:.3f}",
                  f"* ROI rata-rata terbaik {test['best_roi']:+.2f}% — p = {test['p_roi']:.3f} "
                  f"(median 'terbaik' dari pengelompokan acak: {test['median_best_roi']:+.2f}%)",
                  f"* simpangan baku ROI di dalam arsitektur {test['sd_within']:.2f} vs "
                  f"antar arsitektur {test['sd_between']:.2f}", "",
                  ("p < 0,05: arsitektur terbaik kemungkinan memang lebih baik."
                   if test["p_sharpe"] < 0.05 else
                   "p ≥ 0,05: peringkat di atas **tidak bisa dibedakan dari keberuntungan "
                   "seed**. Tambah seed sebelum memilih arsitektur.")]
    (out_dir / "gabungan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_seed_spread(allr, out, out_dir / "gabungan_roi_sharpe.png")

    print(f"\n{'=' * 100}\n GABUNGAN {n_tags} SEED ({seeds}) — diurutkan menurut Sharpe rata-rata\n"
          f"{'=' * 100}")
    print(f" {'arsitektur':<12}{'ROI rata':>10}{'ROI min':>10}{'ROI maks':>10}{'untung':>8}"
          f"{'Sharpe':>8}{'min':>7}{'maks':>7}{'MaxDD':>9}{'bal.acc':>9}{'AUC':>8}")
    for _, r in out.iterrows():
        print(f" {r['arsitektur']:<12}{r['roi_rata_pct']:>+9.2f}%{r['roi_min_pct']:>+9.2f}%"
              f"{r['roi_max_pct']:>+9.2f}%{str(r['seed_untung']) + '/' + str(r['seed_selesai']):>8}"
              f"{r['sharpe_rata']:>8.2f}{r['sharpe_min']:>7.2f}{r['sharpe_max']:>7.2f}"
              f"{r['max_dd_rata_pct']:>8.2f}%{r['balanced_acc_rata']:>9.4f}{r['auc_rata']:>8.4f}")
    if test:
        print(f"\n Uji permutasi: Sharpe terbaik {test['best_sharpe']:.2f} ({test['best_arch']}) "
              f"p = {test['p_sharpe']:.3f} | ROI terbaik {test['best_roi']:+.2f}% "
              f"p = {test['p_roi']:.3f}")
        if test["p_sharpe"] >= 0.05:
            print(" -> selisih antar arsitektur TIDAK bisa dibedakan dari keberuntungan seed.")
    print(f"\n Berkas: {out_dir}/gabungan.md | .csv | semua_run.csv | gabungan_roi_sharpe.png")
    return out


def permutation_test(allr: pd.DataFrame, n_perm: int = 20_000, seed: int = 0) -> dict:
    """
    Seberapa sering pengelompokan ACAK run ke arsitektur menghasilkan
    'pemenang' sebaik yang teramati? Bila sering (p besar), selisih antar
    arsitektur tidak bisa dibedakan dari variasi seed. Mengoreksi masalah
    "pilih yang terbaik dari banyak": dengan 9 arsitektur, salah satunya
    pasti terlihat unggul walaupun semuanya setara.
    """
    groups = allr["arsitektur"].to_numpy()
    roi = allr["roi_pct"].to_numpy(dtype=float)
    sh = allr["sharpe"].to_numpy(dtype=float)
    labels, codes = np.unique(groups, return_inverse=True)
    counts = np.bincount(codes)

    def best(v, c):
        return (np.bincount(c, weights=v) / counts).max()

    obs_roi, obs_sh = best(roi, codes), best(sh, codes)
    rng = np.random.default_rng(seed)
    perm_roi = np.empty(n_perm)
    perm_sh = np.empty(n_perm)
    for i in range(n_perm):
        c = rng.permutation(codes)
        perm_roi[i], perm_sh[i] = best(roi, c), best(sh, c)
    means_sh = np.bincount(codes, weights=sh) / counts
    g = allr.groupby("arsitektur")["roi_pct"]
    return {
        "n_perm": n_perm,
        "best_arch": str(labels[means_sh.argmax()]),
        "best_sharpe": float(obs_sh), "p_sharpe": float((perm_sh >= obs_sh).mean()),
        "best_roi": float(obs_roi), "p_roi": float((perm_roi >= obs_roi).mean()),
        "median_best_roi": float(np.median(perm_roi)),
        "sd_within": float(g.std(ddof=1).mean()),
        "sd_between": float(g.mean().std(ddof=1)),
    }


def plot_seed_spread(allr: pd.DataFrame, agg: pd.DataFrame, path: Path) -> None:
    """Dot plot: tiap titik = satu seed, garis tebal = rata-rata. Menunjukkan sebaran."""
    import matplotlib.pyplot as plt
    order = agg.sort_values("sharpe_rata")["arsitektur"].tolist()
    ypos = {a: i for i, a in enumerate(order)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * len(order) + 1.9), sharey=True,
                             facecolor=viz.SURFACE, dpi=130)
    for ax, col, mcol, title, unit in (
            (axes[0], "roi_pct", "roi_rata_pct", "ROI out-of-sample per seed", "%"),
            (axes[1], "sharpe", "sharpe_rata", "Sharpe Ratio per seed", "")):
        y = allr["arsitektur"].map(ypos).to_numpy(dtype=float)
        ax.scatter(allr[col], y, s=42, color=viz.NEUTRAL, edgecolor=viz.SURFACE,
                   linewidth=1.2, zorder=3, label="satu seed")
        for _, r in agg.iterrows():
            yi = ypos[r["arsitektur"]]
            lo = allr.loc[allr["arsitektur"] == r["arsitektur"], col]
            ax.plot([lo.min(), lo.max()], [yi, yi], color=viz.GRID, linewidth=2, zorder=2)
            ax.plot([r[mcol]] * 2, [yi - 0.28, yi + 0.28], color=viz.S1, linewidth=3,
                    solid_capstyle="round", zorder=4)
            ax.annotate(f"{r[mcol]:+.2f}{unit}" if unit else f"{r[mcol]:.2f}",
                        (max(lo.max(), r[mcol]), yi), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8.5,
                        color=viz.TEXT)
        ax.axvline(0, color=viz.NEUTRAL, linewidth=1, zorder=1)
        ref = [0.0, *allr[col].astype(float)]
        if col == "roi_pct":
            bh = float(allr["buy_hold_pct"].iloc[0])
            ref.append(bh)
            ax.axvline(bh, color=viz.S2, linewidth=1.5, linestyle="--", label=f"Buy & Hold {bh:+.2f}%")
        ax.plot([], [], color=viz.S1, linewidth=3, label="rata-rata")
        lo_, hi_ = min(ref), max(ref)
        pad = max(hi_ - lo_, 1.0) * 0.18
        ax.set_xlim(lo_ - pad, hi_ + pad * 1.6)
        viz.style_axes(ax, title, unit, "")
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=viz.TEXT_2, loc="lower right")
    axes[0].set_yticks(range(len(order)), order)
    viz.save(fig, path)


# ======================================================================
def pinned_data(cfg: Config, out_dir: Path, settings: dict, use_cache: bool) -> pd.DataFrame:
    """
    Data dikunci per tag: semua arsitektur dalam satu perbandingan memakai
    candle yang PERSIS sama, walaupun dilatih bertahap pada hari berbeda
    (cache data diperbarui harian dan akan menambah candle baru).
    """
    snap = out_dir / "data.csv.gz"
    sp = out_dir / "pengaturan.json"
    if snap.exists():
        df = pd.read_csv(snap)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("s")
        print(f"[1/5] Data Collection — snapshot perbandingan: {len(df):,} candle "
              f"({df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]})")
        return df
    df = collect(cfg, use_cache=use_cache)
    if "data_end" in settings:          # snapshot hilang (mis. repo hasil clone)
        t = df["timestamp"]
        df = df[(t >= pd.Timestamp(settings["data_start"]))
                & (t <= pd.Timestamp(settings["data_end"]))].reset_index(drop=True)
        if len(df) != settings["n_candle"]:
            raise SystemExit(f"Data tidak bisa dicocokkan dengan perbandingan ini "
                             f"({len(df)} vs {settings['n_candle']} candle). Pakai --tag baru.")
    df.to_csv(snap, index=False)
    settings.update(data_start=str(df["timestamp"].iloc[0]),
                    data_end=str(df["timestamp"].iloc[-1]), n_candle=len(df))
    dump_json(sp, settings)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Bandingkan arsitektur deep learning")
    ap.add_argument("--archs", nargs="+", default=list(ARCHITECTURES),
                    choices=list(ARCHITECTURES), metavar="ARCH",
                    help=f"pilihan: {', '.join(ARCHITECTURES)} (default: semua)")
    ap.add_argument("--tag", default=None,
                    help="nama perbandingan; tag yang sama = hasil digabung")
    ap.add_argument("--summary-only", action="store_true",
                    help="hanya buat ulang tabel & grafik dari hasil yang ada")
    ap.add_argument("--aggregate", nargs="+", metavar="TAG", default=None,
                    help="gabungkan beberapa tag (seed berbeda) -> reports/compare/<--tag>")
    ap.add_argument("--years", type=float, default=8.0)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--source", default="auto",
                    choices=["auto", "binance", "yahoo", "bitstamp", "synthetic", "csv"])
    ap.add_argument("--csv-path", default="")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--ensemble", type=int, default=1,
                    help="model per ensemble untuk SEMUA arsitektur (default 1)")
    ap.add_argument("--n-folds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--with-final", action="store_true",
                    help="latih juga model final tiap arsitektur (untuk sinyal live)")
    ap.add_argument("--data-from", metavar="TAG", default=None,
                    help="pakai snapshot data dari tag lain (mis. seed berbeda, candle sama)")
    a = ap.parse_args()

    if a.aggregate:
        aggregate(a.aggregate, COMPARE_DIR / (a.tag or "gabungan"))
        return
    tag = a.tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = COMPARE_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary_only:
        summarize(out_dir)
        return

    cfg = Config(source=a.source, csv_path=a.csv_path,
                 history_days=a.days or int(round(a.years * 365.25)), ensemble=a.ensemble)
    for k, v in (("n_folds", a.n_folds), ("epochs", a.epochs), ("random_state", a.seed)):
        if v is not None:
            setattr(cfg, k, v)

    # konsistensi: tag yang sudah ada harus memakai pengaturan yang sama
    settings = {"source": cfg.source, "history_days": cfg.history_days,
                "ensemble": cfg.ensemble, "n_folds": cfg.n_folds, "epochs": cfg.epochs,
                "seed": cfg.random_state}
    sp = out_dir / "pengaturan.json"
    if sp.exists():
        old = json.loads(sp.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"Pengaturan berbeda dari perbandingan '{tag}' yang ada: {diff}. "
                             f"Pakai --tag baru agar perbandingan tetap adil.")
        settings = {**old, **settings}          # bawa data_start/data_end/n_candle
    if a.data_from:
        src = COMPARE_DIR / a.data_from
        if not (src / "data.csv.gz").exists():
            raise SystemExit(f"Tag {a.data_from} tidak punya snapshot data")
        s = json.loads((src / "pengaturan.json").read_text(encoding="utf-8"))
        pinned = {k: s[k] for k in ("data_start", "data_end", "n_candle")}
        clash = {k: (settings[k], v) for k, v in pinned.items()
                 if k in settings and settings[k] != v}
        if clash:
            raise SystemExit(f"Tag {tag} sudah memakai data lain: {clash}")
        if not (out_dir / "data.csv.gz").exists():
            shutil.copy2(src / "data.csv.gz", out_dir / "data.csv.gz")
        settings.update(pinned)
    dump_json(sp, settings)
    print("=" * 72)
    print(f" PERBANDINGAN ARSITEKTUR — {len(a.archs)} arsitektur, tag {tag}")
    print(f" ensemble {cfg.ensemble} | {cfg.n_folds} fold | seed {cfg.random_state} | "
          f"data {cfg.history_days / 365.25:.1f} tahun")
    print("=" * 72)
    df_raw = pinned_data(cfg, out_dir, settings, use_cache=not a.no_cache)
    df_feat, feature_cols = build_features(df_raw, cfg)
    cfg.feature_cols = feature_cols

    for arch in a.archs:
        train_one(arch, cfg, df_raw, df_feat, feature_cols, out_dir, a.with_final)
        summarize(out_dir)


if __name__ == "__main__":
    main()
