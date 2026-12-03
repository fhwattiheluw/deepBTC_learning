"""
TAHAP 1 — PENGUMPULAN DATA (DATA COLLECTION)
============================================
Mengambil data OHLCV BTC real dari sumber publik, menyimpannya sebagai cache
CSV, dan mengembalikan DataFrame yang sudah bersih & terurut waktu.

Urutan sumber pada mode "auto":
    1. Binance REST  /api/v3/klines   (paling akurat untuk BTCUSDT, tanpa API key)
    2. Yahoo Finance /v8/finance/chart (fallback bila Binance diblokir/geo-block)
    3. Bitstamp BTC/USD via GitHub     (data real per menit, diperbarui harian)
    4. Synthetic generator             (hanya untuk uji pipeline, BUKAN data real)

Jalankan mandiri:
    python model_building/data_collection.py --timeframe 4H --years 8
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from shared.config import DATA_DIR, TIMEFRAMES, Config, interval_offset, normalize_interval

BITSTAMP_GH = "https://raw.githubusercontent.com/ff137/bitstamp-btcusd-minute-data/main/data"
BITSTAMP_LATEST = f"{BITSTAMP_GH}/updates/btcusd_bitstamp_1min_latest.csv"
BITSTAMP_BULK = f"{BITSTAMP_GH}/historical/btcusd_bitstamp_1min_2012-2025.csv.gz"
BITSTAMP_BULK_END = pd.Timestamp("2025-01-07", tz="UTC")
BINANCE_URL = "https://api.binance.com/api/v3/klines"
BINANCE_URL_ALT = "https://data-api.binance.vision/api/v3/klines"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

OHLCV = ["open", "high", "low", "close", "volume"]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; btc-dl-pipeline/1.0)"}

def _freq(interval: str) -> str:
    return TIMEFRAMES[normalize_interval(interval)]["freq"]


# ======================================================================
# Sumber 1: Binance
# ======================================================================
def fetch_binance(symbol: str, interval: str, days: int,
                  timeout: int = 20) -> pd.DataFrame:
    """Ambil klines Binance secara paginasi (maks 1000 candle per request)."""
    iv = TIMEFRAMES[normalize_interval(interval)]["binance"]
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - days * 86_400_000
    rows: list[list] = []
    last_error: Exception | None = None

    for base_url in (BINANCE_URL, BINANCE_URL_ALT):
        rows, cursor = [], start_ms
        try:
            while cursor < end_ms:
                resp = requests.get(
                    base_url,
                    params={"symbol": symbol, "interval": iv, "startTime": cursor,
                            "endTime": end_ms, "limit": 1000},
                    headers=HEADERS, timeout=timeout,
                )
                resp.raise_for_status()
                batch = resp.json()
                if not batch:
                    break
                rows.extend(batch)
                # lanjut dari close_time + 1 ms: benar untuk interval tetap
                # maupun 1M (panjang bulan berbeda-beda)
                cursor = int(batch[-1][6]) + 1
                if len(batch) < 1000:
                    break
                time.sleep(0.25)  # hormati rate limit
            if rows:
                break
        except Exception as exc:                       # noqa: BLE001
            last_error = exc
            continue

    if not rows:
        raise RuntimeError(f"Binance gagal: {last_error}")

    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_base", "taker_quote", "ignore"])
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df[["timestamp", *OHLCV]].astype({c: "float64" for c in OHLCV})
    return df


# ======================================================================
# Sumber 2: Yahoo Finance
# ======================================================================
def fetch_yahoo(symbol: str, interval: str, days: int,
                timeout: int = 20) -> pd.DataFrame:
    """Fallback Yahoo Finance. Interval 1h dibatasi ~730 hari; 4h tidak tersedia."""
    tf = normalize_interval(interval)
    iv = TIMEFRAMES[tf]["yahoo"]
    if iv is None:
        raise ValueError(f"Yahoo Finance tidak menyediakan timeframe {tf}")
    if tf == "1h":
        days = min(days, 729)
    end = int(time.time())
    start = end - days * 86_400
    resp = requests.get(
        YAHOO_URL.format(symbol=symbol),
        params={"period1": start, "period2": end, "interval": iv,
                "includePrePost": "false"},
        headers=HEADERS, timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()["chart"]["result"][0]
    quote = payload["indicators"]["quote"][0]
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(payload["timestamp"], unit="s", utc=True),
        "open": quote["open"], "high": quote["high"],
        "low": quote["low"], "close": quote["close"],
        "volume": quote["volume"],
    })
    return df.dropna(subset=["close"])


# ======================================================================
# Sumber 3: Bitstamp BTC/USD per menit yang di-hosting di GitHub
# ======================================================================
def _download(url: str, dest, timeout: int = 600) -> None:
    """Unduh ke file .part lalu ganti nama: unduhan yang terputus tidak
    meninggalkan file terpotong yang kemudian dianggap cache valid."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(url, headers=HEADERS, timeout=timeout, stream=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.replace(dest)


def fetch_bitstamp_github(interval: str, days: int) -> pd.DataFrame:
    """
    Data BTC/USD 1 menit dari Bitstamp (repo publik ff137/bitstamp-btcusd-minute-data,
    diperbarui harian), lalu di-resample ke `interval`. Berguna bila API bursa
    diblokir. File mentah di-cache di data/ (latest ~55 MB, bulk ~90 MB).
    """
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    raw_dir = DATA_DIR / "bitstamp_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    latest = raw_dir / "btcusd_1min_latest.csv"
    if not latest.exists() or (time.time() - latest.stat().st_mtime) > 86_400:
        print("   mengunduh update harian Bitstamp (~55 MB) ...")
        _download(BITSTAMP_LATEST, latest)
    parts = [latest]
    if start < BITSTAMP_BULK_END:
        bulk = raw_dir / "btcusd_1min_2012_2025.csv.gz"
        if not bulk.exists():
            print("   mengunduh arsip historis Bitstamp (~90 MB) ...")
            _download(BITSTAMP_BULK, bulk)
        parts.insert(0, bulk)

    start_s = int(start.timestamp())
    frames = []
    for f in parts:
        m = pd.read_csv(f)
        frames.append(m[m["timestamp"] >= start_s])
    m = (pd.concat(frames, ignore_index=True)
           .drop_duplicates("timestamp").sort_values("timestamp"))
    m.index = pd.to_datetime(m["timestamp"], unit="s", utc=True)
    return resample_minutes(m, interval)


def resample_minutes(m: pd.DataFrame, interval: str) -> pd.DataFrame:
    """
    Gabungkan candle 1 menit menjadi candle `interval`, dengan batas candle
    sama seperti Binance: 4h mulai 00/04/08.. UTC, 1D mulai 00:00 UTC,
    1W mulai Senin 00:00 UTC, 1M mulai tanggal 1 00:00 UTC.
    Candle pertama dan terakhir dibuang bila menitnya tidak lengkap.
    """
    freq = _freq(interval)
    how = {"open": "first", "high": "max", "low": "min", "close": "last",
           "volume": "sum", "timestamp": "count"}
    if freq.startswith("W-"):
        agg = m.resample(freq, closed="left", label="left").agg(how)
    else:
        agg = m.resample(freq).agg(how)
    def need(start):
        return int(((start + interval_offset(interval)) - start) / pd.Timedelta("1min"))
    # candle pertama & terakhir bisa terpotong (data mulai/berakhir di tengah candle)
    if len(agg) and agg["timestamp"].iloc[-1] < need(agg.index[-1]):
        agg = agg.iloc[:-1]
    if len(agg) and agg["timestamp"].iloc[0] < need(agg.index[0]):
        agg = agg.iloc[1:]
    return (agg.drop(columns="timestamp").dropna()
               .reset_index(names="timestamp"))


# ======================================================================
# Sumber 4: Synthetic (untuk uji pipeline tanpa internet)
# ======================================================================
def fetch_synthetic(interval: str, days: int, seed: int = 7) -> pd.DataFrame:
    """
    Generator harga sintetis (GBM + rezim tren + volatility clustering).
    HANYA untuk menguji bahwa pipeline berjalan. Hasil backtest di atas data
    sintetis tidak punya arti ekonomi apa pun.
    """
    tf = normalize_interval(interval)
    rng = np.random.default_rng(seed)
    hours = 24 * 365 / TIMEFRAMES[tf]["bars_per_year"]        # jam per candle
    n = max(int(days * 24 / hours), 10)
    scale = np.sqrt(hours)                                    # volatilitas ~ akar waktu

    # rezim tren bergantian
    regime = np.repeat(rng.normal(0, 0.00035 * hours, size=max(n // 160, 1)), 160)[:n]
    if len(regime) < n:
        regime = np.pad(regime, (0, n - len(regime)))

    # volatilitas GARCH-like
    vol = np.empty(n)
    vol[0] = 0.006 * scale
    shock = rng.standard_normal(n)
    floor = (1e-3 * scale) ** 2
    for i in range(1, n):
        vol[i] = np.sqrt(floor + 0.90 * vol[i - 1] ** 2 + 0.08 * (vol[i - 1] * shock[i - 1]) ** 2)

    ret = regime + vol * shock
    close = 30_000 * np.exp(np.cumsum(ret))

    freq = _freq(tf)
    now = pd.Timestamp.now(tz=timezone.utc)
    end = now.floor(freq) if freq in ("h", "4h", "D") else now
    idx = pd.date_range(end=end, periods=n, freq=freq)

    high = close * (1 + np.abs(rng.normal(0, 0.0035 * scale, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0035 * scale, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = np.abs(rng.lognormal(6.0, 0.8, n)) * (1 + 8 * np.abs(ret))

    hi = np.maximum.reduce([high, open_, close])
    lo = np.minimum.reduce([low, open_, close])
    return pd.DataFrame({"timestamp": idx, "open": open_, "high": hi,
                         "low": lo, "close": close, "volume": volume})


# ======================================================================
# Pembersihan & validasi kualitas data
# ======================================================================
def clean_ohlcv(df: pd.DataFrame, interval: str, verbose: bool = True,
                now: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Bersihkan OHLCV agar setiap baris = tepat satu candle yang SUDAH TUTUP:
      * buang baris harga <= 0 / NaN; volume 0 tetap sah (pasar sepi)
      * perbaiki candle tidak konsisten (high < open/close, low > open/close)
      * isi celah waktu dengan candle datar (harga = close sebelumnya, volume 0)
        sehingga lookback, horizon label, dan max_hold selalu = waktu nyata
      * buang candle yang masih berjalan (timestamp + interval > sekarang);
        bila tidak, sinyal live diambil dari candle setengah jadi
    """
    freq, off = _freq(interval), interval_offset(interval)
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = (df.dropna(subset=OHLCV)
            .drop_duplicates(subset="timestamp")
            .sort_values("timestamp"))
    prices = ["open", "high", "low", "close"]
    df = df[(df[prices] > 0).all(axis=1) & (df["volume"] >= 0)]

    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)

    now = pd.Timestamp.now(tz="UTC") if now is None else now
    dropped = 0
    while len(df) and df["timestamp"].iloc[-1] + off > now:   # candle belum tutup
        df = df.iloc[:-1]
        dropped += 1
    if dropped and verbose:
        print(f"   candle berjalan dibuang: {dropped}")

    if len(df) > 1:
        grid = pd.date_range(df["timestamp"].iloc[0], df["timestamp"].iloc[-1],
                             freq=freq, tz="UTC")
        aligned = df["timestamp"].isin(grid).all()
        n_missing = len(grid) - len(df)
        if not aligned and verbose:
            print(f"   [warn] timestamp tidak sejajar batas candle {interval}; "
                  f"celah tidak diisi")
        if aligned and n_missing > 0:
            df = df.set_index("timestamp").reindex(grid)
            filled = df["close"].isna()
            df["close"] = df["close"].ffill()
            for c in ("open", "high", "low"):
                df[c] = df[c].fillna(df["close"])
            df["volume"] = df["volume"].fillna(0.0)
            df = df.rename_axis("timestamp").reset_index()
            if verbose:
                print(f"   [info] {int(filled.sum())} candle hilang diisi candle datar "
                      f"(bursa down / tidak ada transaksi)")
    return df.reset_index(drop=True)


def quality_report(df: pd.DataFrame) -> dict:
    rep = {
        "rows": int(len(df)),
        "start": str(df["timestamp"].iloc[0]),
        "end": str(df["timestamp"].iloc[-1]),
        "missing_values": int(df.isna().sum().sum()),
        "price_min": float(df["close"].min()),
        "price_max": float(df["close"].max()),
        "price_last": float(df["close"].iloc[-1]),
    }
    return rep


# ======================================================================
# API utama
# ======================================================================
def _cache_usable(cache, cfg: Config, verbose: bool) -> bool:
    """
    Cache hanya dipakai bila (1) berasal dari sumber yang sama, (2) mencakup
    seluruh periode `history_days` yang diminta, dan (3) masih segar (tidak
    ketinggalan lebih dari satu candle + 1 hari).
    Tanpa pengecekan ini, mengganti --source atau --days diam-diam diabaikan.
    """
    if not cache.exists():
        return False
    try:
        ts = pd.read_csv(cache, usecols=["timestamp"])["timestamp"]
        first = pd.to_datetime(ts.iloc[0], utc=True)
        last = pd.to_datetime(ts.iloc[-1], utc=True)
    except Exception:                                   # noqa: BLE001
        return False
    now = pd.Timestamp.now(tz="UTC")
    off = interval_offset(cfg.interval)
    candle = (first + off) - first
    need_start = now - pd.Timedelta(days=cfg.history_days) + candle + pd.Timedelta(days=2)
    # segar = candle tutup berikutnya setelah `last` belum lewat lebih dari 1 hari
    fresh = last + 2 * off + pd.Timedelta(days=1) > now
    covers = first <= need_start
    if verbose and not (fresh and covers):
        why = "kedaluwarsa" if not fresh else "tidak mencakup periode yang diminta"
        print(f"[1/5] Data Collection — cache {cache.name} {why}, unduh ulang")
    return fresh and covers


def collect(cfg: Config, use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Kembalikan DataFrame OHLCV siap pakai; otomatis cache ke data/*.csv."""
    # cache dikunci per sumber: data Binance, Yahoo, dan Bitstamp tidak tercampur
    cache = DATA_DIR / f"{cfg.symbol}_{cfg.interval}_{cfg.source}.csv"

    if cfg.source == "csv":
        if not cfg.csv_path:
            raise ValueError("source='csv' membutuhkan cfg.csv_path")
        df = pd.read_csv(cfg.csv_path)
        df.columns = [c.lower() for c in df.columns]
        used = f"csv:{cfg.csv_path}"
    elif cfg.source != "synthetic" and use_cache and _cache_usable(cache, cfg, verbose):
        df = pd.read_csv(cache)
        df = df[pd.to_datetime(df["timestamp"], utc=True)
                >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=cfg.history_days)]
        used = f"cache:{cache.name}"
        if verbose:
            print(f"[1/5] Data Collection — memakai cache {cache.name}")
    else:
        order = {"auto": ["binance", "yahoo", "bitstamp", "synthetic"],
                 "binance": ["binance"], "yahoo": ["yahoo"],
                 "bitstamp": ["bitstamp"],
                 "synthetic": ["synthetic"]}[cfg.source]
        df, used = None, "none"
        for src in order:
            try:
                if verbose:
                    print(f"[1/5] Data Collection — mencoba sumber: {src} ...")
                if src == "binance":
                    df = fetch_binance(cfg.symbol, cfg.interval, cfg.history_days)
                elif src == "yahoo":
                    df = fetch_yahoo(cfg.yf_symbol, cfg.interval, cfg.history_days)
                elif src == "bitstamp":
                    df = fetch_bitstamp_github(cfg.interval, cfg.history_days)
                else:
                    df = fetch_synthetic(cfg.interval, cfg.history_days)
                used = src
                break
            except Exception as exc:                   # noqa: BLE001
                print(f"   [gagal] {src}: {type(exc).__name__}: {exc}")
        if df is None:
            raise RuntimeError("Semua sumber data gagal.")

    df = clean_ohlcv(df, cfg.interval, verbose=verbose)
    if used not in ("synthetic", "none") and not used.startswith(("cache", "csv")):
        df.to_csv(cache, index=False)

    if verbose:
        rep = quality_report(df)
        print(f"   sumber   : {used}")
        print(f"   jumlah   : {rep['rows']} bar  ({cfg.interval})")
        print(f"   periode  : {rep['start']}  ->  {rep['end']}")
        print(f"   harga    : min {rep['price_min']:,.0f} | max {rep['price_max']:,.0f} "
              f"| terakhir {rep['price_last']:,.0f}")
        if used == "synthetic":
            print("   [PENTING] data SINTETIS — gunakan hanya untuk uji pipeline.")

    df.attrs["source"] = used
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Unduh data OHLCV BTC")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--timeframe", "--interval", dest="interval", default="1h",
                    help="1h | 4H | 1D | 1W | 1M")
    ap.add_argument("--years", type=float, default=8.0, help="jumlah tahun terakhir")
    ap.add_argument("--days", type=int, default=None, help="menimpa --years")
    ap.add_argument("--source", default="auto",
                    choices=["auto", "binance", "yahoo", "bitstamp", "synthetic"])
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    c = Config.for_timeframe(a.interval, symbol=a.symbol, source=a.source,
                             history_days=a.days or int(round(a.years * 365.25)))
    data = collect(c, use_cache=not a.no_cache)
    print(data.tail(3).to_string(index=False))
