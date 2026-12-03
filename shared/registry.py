"""
shared/registry.py — PENYIMPANAN MODEL BERVERSI
===============================================
Setiap training menghasilkan satu folder run yang berdiri sendiri dan tidak
pernah ditimpa oleh training berikutnya:

    models/
      LATEST                          <- nama run terbaru (dibaca otomatis)
      20261203_0915_BTCUSDT_1h_cnn_bigru/
        manifest.json                 <- ringkasan: data, periode, fold, threshold, metrik
        config.json                   <- semua parameter (fitur, label, risiko)
        metrics.json                  <- evaluasi lengkap
        reference_stats.json          <- baseline distribusi fitur untuk monitoring drift
        wf_predictions.csv            <- prediksi out-of-sample yang dibuat saat training
        final/                        <- model untuk sinyal live & forward test
          member_0..k/  ensemble_meta.json  scaler.joblib
        folds/
          fold_1/                     <- model walk-forward fold 1 + scaler + fold.json
          ...

Model fold dipakai simulasi historis (setiap periode diprediksi oleh model
yang hanya melihat data sebelumnya). Model final dipakai untuk sinyal live dan
forward test pada data SETELAH training.

    python -m shared.registry            # daftar model tersimpan
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from shared.config import ARTIFACT_DIR, ROOT, Config, dump_json

MODELS_DIR = ROOT / "models"
LATEST_FILE = MODELS_DIR / "LATEST"


def new_run_dir(cfg: Config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run = MODELS_DIR / f"{stamp}_{cfg.symbol}_{cfg.interval}_{cfg.arch}"
    (run / "final").mkdir(parents=True, exist_ok=False)
    return run


def set_latest(run_dir: Path) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FILE.write_text(Path(run_dir).name + "\n", encoding="utf-8")


def resolve(model: str | Path | None = None) -> Path:
    """
    Cari folder model:
      * path folder yang diberikan, atau nama run di dalam models/
      * None -> run di models/LATEST
      * fallback: artifacts/ (format lama sebelum registry)
    """
    if model:
        p = Path(model)
        for cand in (p, MODELS_DIR / str(model)):
            if (cand / "config.json").exists():
                return cand.resolve()
        raise FileNotFoundError(f"model '{model}' tidak ditemukan "
                                f"(cek: python -m shared.registry)")
    if LATEST_FILE.exists():
        run = MODELS_DIR / LATEST_FILE.read_text(encoding="utf-8").strip()
        if (run / "config.json").exists():
            return run.resolve()
    if (ARTIFACT_DIR / "config.json").exists():
        return ARTIFACT_DIR.resolve()
    raise FileNotFoundError("Belum ada model tersimpan. Jalankan "
                            "'python model_building/train_model.py' lebih dulu.")


def final_dir(run_dir: Path) -> Path:
    """Folder model final; artifact format lama menyimpannya langsung di root."""
    f = Path(run_dir) / "final"
    return f if f.exists() else Path(run_dir)


def fold_dirs(run_dir: Path) -> list[Path]:
    base = Path(run_dir) / "folds"
    if not base.exists():
        return []
    return sorted(base.glob("fold_*"), key=lambda p: int(p.name.split("_")[1]))


def read_manifest(run_dir: Path) -> dict:
    p = Path(run_dir) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def write_manifest(run_dir: Path, manifest: dict) -> None:
    files = {}
    for f in sorted(Path(run_dir).rglob("*")):
        if f.is_file() and f.name != "manifest.json":
            files[str(f.relative_to(run_dir))] = f.stat().st_size
    manifest["files"] = files
    manifest["size_mb"] = round(sum(files.values()) / 1e6, 2)
    dump_json(Path(run_dir) / "manifest.json", manifest)


def list_runs() -> list[dict]:
    latest = LATEST_FILE.read_text(encoding="utf-8").strip() if LATEST_FILE.exists() else ""
    out = []
    for run in sorted(MODELS_DIR.glob("*/")):
        if not (run / "config.json").exists():
            continue
        m = read_manifest(run)
        s = m.get("walkforward_summary", {})
        out.append({
            "run": run.name, "latest": run.name == latest,
            "data": f"{m.get('data_start', '?')[:10]} -> {m.get('data_end', '?')[:10]}",
            "folds": len(m.get("folds", [])),
            "fold_profit": s.get("fold_profit"),
            "threshold_live": (round(m["final"]["threshold_live"], 3)
                               if m.get("final", {}).get("threshold_live") is not None else None),
            "size_mb": m.get("size_mb"),
        })
    return out


if __name__ == "__main__":
    runs = list_runs()
    if not runs:
        print("Belum ada model di models/. Latih dulu: python model_building/train_model.py")
    for r in runs:
        mark = "*" if r["latest"] else " "
        print(f"{mark} {r['run']:<44} data {r['data']}  fold {r['folds']} "
              f"(untung {r['fold_profit']})  threshold {r['threshold_live']}  "
              f"{r['size_mb']} MB")
    if runs:
        print("\n* = LATEST (dipakai otomatis). Pilih run lain dengan --model <nama>.")
