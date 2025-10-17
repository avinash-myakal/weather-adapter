from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
from typing import Iterable

import os
import glob
import subprocess
import xarray as xr
import pandas as pd
import numpy as np
import pvlib
import warnings
from tqdm import tqdm
import json
import boto3
import tempfile
import shutil
import logging
import warnings
import pathlib, gzip

# --- Ladybug (EPW writer) ---
try:
    from ladybug.epw import EPW
    from ladybug.location import Location  # provided by the 'ladybug-core' PyPI package
except Exception as e:
    EPW = None
    _LADYBUG_IMPORT_ERROR = e
else:
    _LADYBUG_IMPORT_ERROR = None



# Scenario configuration
SCEN_MAP = {"8.5", "4.5", "2.6"}
SCENARIO_INPUT = os.getenv("SCENARIO", "8.5").strip()
if SCENARIO_INPUT not in SCEN_MAP:
    raise SystemExit("Invalid scenario in environment: choose one of 8.5, 4.5, 2.6.")

RUN_ID = os.getenv("RUN_ID", "run")

# S3 configuration
S3_ENDPOINT = os.getenv("S3_ENDPOINT")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY")
S3_BUCKET = os.getenv("S3_BUCKET")
S3_NETCDF_PREFIX = os.getenv("S3_NETCDF_PREFIX")  # e.g. weather/netcdf
S3_OBS_PREFIX = os.getenv("S3_OBS_PREFIX")        # e.g. weather/observed
S3_OUTPUT_PREFIX = os.getenv("S3_OUTPUT_PREFIX", "weather/epw")


_missing = [k for k,v in {
    "S3_ENDPOINT":S3_ENDPOINT, "S3_ACCESS_KEY":S3_ACCESS_KEY,
    "S3_SECRET_KEY":S3_SECRET_KEY, "S3_BUCKET":S3_BUCKET,
    "S3_NETCDF_PREFIX":S3_NETCDF_PREFIX, "S3_OBS_PREFIX":S3_OBS_PREFIX}.items() if not v]
if _missing:
    raise SystemExit(f"Missing required environment vars for S3: {', '.join(_missing)}")

# Immediately prepare directories and files for top‑level code.  Without this,
# the subsequent loops that process NetCDF and observational data would fail
# because INPUT_DIR_* and FILE* variables are not defined.  These calls
# populate the globals based on either S3 configuration or local defaults.
(
    INPUT_DIR_temp,
    INPUT_DIR_rh,
    INPUT_DIR_ps,
    INPUT_DIR_sfcWind,
    INPUT_DIR_uas,
    INPUT_DIR_vas,
    INPUT_DIR_rsds,
    INPUT_DIR_pr,
) = (None, None, None, None, None, None, None, None)  # type: ignore[assignment]



def preflight() -> None:
    """Environment & worker sanity checks so we fail fast.
    - Verifies R + MBC are usable
    - Smoke-tests the QDM and MBCn R workers with tiny data
    All messages go through logging so they show up in container logs.
    """
    import tempfile
    from pathlib import Path

    log = logging.getLogger(__name__)
    log.info("Preflight: starting environment checks")

    # ---- 0) Rscript presence (quick and quiet)
    try:
        p = subprocess.run(
            [os.getenv("RSCRIPT", "Rscript"), "--version"],
            capture_output=True, text=True, timeout=30
        )
        assert p.returncode == 0, f"Rscript not available: {p.stderr or p.stdout}"
        log.info("Preflight: Rscript detected: %s", (p.stdout or p.stderr).strip().splitlines()[0])
    except Exception as e:
        raise RuntimeError(f"Preflight failed: Rscript check: {e}")

    # ---- 1) MBC library loads inside R
    try:
        p = subprocess.run(
            ["R", "-q", "-e",
             "suppressPackageStartupMessages(library(MBC)); "
             "cat('MBC OK ', as.character(packageVersion('MBC')), '\\n')"],
            capture_output=True, text=True, timeout=60
        )
        assert p.returncode == 0 and "MBC OK" in (p.stdout or ""), f"MBC not usable: {p.stderr or p.stdout}"
        log.info("Preflight: %s", (p.stdout or "").strip())
    except Exception as e:
        raise RuntimeError(f"Preflight failed: R/MBC load: {e}")

    # ---- 2) QDM worker smoke test
    try:
        with tempfile.TemporaryDirectory(prefix="qdm_smoke_") as tmpd:
            t = pd.date_range("2000-01-01", periods=24, freq="h", tz="UTC")
            mk = lambda a: pd.DataFrame({"timestamp": t, "value": a})
            Path(tmpd, "hist.csv").write_text(mk(np.linspace(0.0, 1.0, 24)).to_csv(index=False))
            Path(tmpd, "fut.csv").write_text(mk(np.linspace(0.1, 1.1, 24)).to_csv(index=False))
            Path(tmpd, "obs.csv").write_text(mk(np.linspace(0.2, 1.2, 24)).to_csv(index=False))
            out_h = Path(tmpd, "h.csv"); out_p = Path(tmpd, "p.csv")

            cmd = [
                os.getenv("RSCRIPT", "Rscript"),
                str(Path(__file__).with_name("qdm_worker.R")),
                f"--hist={Path(tmpd,'hist.csv')}",
                f"--fut={Path(tmpd,'fut.csv')}",
                f"--obs={Path(tmpd,'obs.csv')}",
                "--ratio=false",
                f"--out-h={out_h}",
                f"--out-p={out_p}",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            assert p.returncode == 0, f"QDM smoke failed: {p.stderr or p.stdout}"
            assert out_h.exists() and out_p.exists(), "QDM smoke outputs missing"
            log.info("Preflight: QDM worker smoke test OK")
    except Exception as e:
        raise RuntimeError(f"Preflight failed: QDM worker: {e}")

    # ---- 3) MBCn worker smoke test
    try:
        with tempfile.TemporaryDirectory(prefix="mbcn_smoke_") as tmpd:
            t = pd.date_range("2000-01-01", periods=24, freq="h", tz="UTC")
            def mk_panel(scale: float) -> pd.DataFrame:
                return pd.DataFrame({
                    "timestamp": t,
                    "tas":     np.linspace(10, 15, 24)*scale,
                    "hurs":    np.linspace(50, 60, 24)*scale,
                    "ps":      np.linspace(101000, 101500, 24),
                    "sfcWind": np.linspace(1, 5, 24)
                })
            oc = mk_panel(1.0); mc = mk_panel(0.9); mp = mk_panel(1.1)
            Path(tmpd,"oc.csv").write_text(oc.to_csv(index=False))
            Path(tmpd,"mc.csv").write_text(mc.to_csv(index=False))
            Path(tmpd,"mp.csv").write_text(mp.to_csv(index=False))
            out_c = Path(tmpd,"c.csv"); out_p = Path(tmpd,"p.csv")

            cmd = [
                os.getenv("RSCRIPT", "Rscript"),
                str(Path(__file__).with_name("mbcn_worker.R")),
                f"--oc={Path(tmpd,'oc.csv')}",
                f"--mc={Path(tmpd,'mc.csv')}",
                f"--mp={Path(tmpd,'mp.csv')}",
                "--iter-max=5",
                f"--out-c={out_c}",
                f"--out-p={out_p}",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            assert p.returncode == 0, f"MBCn smoke failed: {p.stderr or p.stdout}"
            assert out_c.exists() and out_p.exists(), "MBCn smoke outputs missing"
            log.info("Preflight: MBCn worker smoke test OK")
    except Exception as e:
        raise RuntimeError(f"Preflight failed: MBCn worker: {e}")

    log.info("Preflight: all checks passed ✅")





def _s3():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
    )

def _download_prefix(bucket: str, prefix: str, local_dir: str) -> None:
    s3 = _s3()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            rel = key[len(prefix):].lstrip("/")
            dst = os.path.join(local_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            s3.download_file(bucket, key, dst)

def _upload_dir(bucket: str, prefix: str, local_dir: str) -> None:
    s3 = _s3()
    for root, _, files in os.walk(local_dir):
        for f in files:
            lp = os.path.join(root, f)
            rel = os.path.relpath(lp, local_dir).replace(os.sep, "/")
            s3.upload_file(lp, bucket, f"{prefix.rstrip('/')}/{rel}")


def prepare_input_directories() -> dict[str, str]:
    """
    Download per-variable NetCDF folders for the chosen scenario into a temp dir
    and return a dict {var_name -> local_path}.
    """
    tmp = tempfile.mkdtemp(prefix=f"weather_nc_rcp{SCENARIO_INPUT.replace('.','')}_")
    # map variable -> subfolder name used under your S3 layout
    var_code = {"temp":"tas","rh":"hurs","ps":"ps","sfcWind":"sfcWind",
                "uas":"uas","vas":"vas","rsds":"rsds","pr":"pr"}

    # build scenario folder name (your MinIO layout uses rcp85/rcp45/rcp26)
    scen_suffix = {"8.5":"85", "4.5":"45", "2.6":"26"}[SCENARIO_INPUT]
    out = {}
    for var, code in var_code.items():
        local_dir = os.path.join(tmp, var)
        os.makedirs(local_dir, exist_ok=True)
        remote_prefix = f"{S3_NETCDF_PREFIX}/rcp{scen_suffix}/{code}/"
        _download_prefix(S3_BUCKET, remote_prefix, local_dir)
        out[var] = local_dir
    return out


def prepare_observed_files() -> list[str]:
    """
    Download observed TXT files into a temp dir and return local paths.
    """
    tmp = tempfile.mkdtemp(prefix="weather_obs_")
    # Use the exact file names you store in MinIO
    names = [
        "Observational Historical Weather Data_344_2001-2010.txt",
        "Observational Historical Weather Data_344_2011-2020.txt",
        "Observational Historical Weather Data_344_2021-2030.txt",
    ]
    paths = []
    for fn in names:
        dst = os.path.join(tmp, fn)
        _s3().download_file(S3_BUCKET, f"{S3_OBS_PREFIX}/{fn}", dst)
        paths.append(dst)
    return paths



# ===================== ADD ONCE (near other small utilities) =====================
# Requires: import numpy as np, import pandas as pd

def _infer_year_from_index(idx) -> int:
    """Infer year from any time-like index (cftime/pandas/strings)."""
    try:
        ts = pd.to_datetime(idx[-1])
    except Exception:
        ts = pd.to_datetime(np.array(idx).astype(str)[-1], errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(np.array(idx).astype(str)[0], errors="coerce")
    if pd.isna(ts):
        raise ValueError("Cannot infer year from index; time coordinates look invalid.")
    return int(ts.year)

def _infer_year_from_index_any(idx) -> int:
    """Infer year robustly from an index that can be cftime/pandas/strings."""
    try:
        ts = pd.to_datetime(idx[-1])
    except Exception:
        ts = pd.to_datetime(np.array(idx).astype(str)[-1], errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(np.array(idx).astype(str)[0], errors="coerce")
    if pd.isna(ts):
        raise ValueError("Cannot infer year from time index.")
    return int(ts.year)

def to_gregorian_by_sequence(series: pd.Series, freq_hours: int, last_hour: int) -> pd.Series:
    """
    Map a 360_day (or any) series onto a Gregorian calendar by sequence.
    - Drop original timestamps; keep value order.
    - Build Gregorian index for that year at freq_hours, ending at last_hour.
    - Pad tail by repeating last values to reach full-year length.
    - Leap years: target is 366 days (so need=48 for 3h, 24 for 6h).
    """
    if series.empty:
        return series

    year = _infer_year_from_index(series.index)

    # 365-day or 366-day target depending on Gregorian leap year
    is_leap = ((year % 4 == 0) and (year % 100 != 0)) or (year % 400 == 0)
    target_days = 366 if is_leap else 365
    target_len = int(target_days * 24 // freq_hours)  # 2920/2928 (3h) or 1460/1464 (6h)

    src_vals = series.to_numpy()

    # Build Gregorian target index (00:00 Jan-01 ... last_hour Dec-31)
    greg_idx = pd.date_range(
        f"{year}-01-01 00:00",
        f"{year}-12-31 {last_hour:02d}:00",
        freq=f"{freq_hours}h"
    )
    # Safety: if pandas length differs, rebuild strictly by periods
    if len(greg_idx) != target_len:
        greg_idx = pd.date_range(start=f"{year}-01-01 00:00", periods=target_len, freq=f"{freq_hours}h")

    # Length adjust:
    # - 360_day source (2880 @3h / 1440 @6h) → pad tail with last 'need' values
    #   * non-leap: need = 40 (3h) / 20 (6h)
    #   * leap:     need = 48 (3h) / 24 (6h)
    if len(src_vals) < target_len:
        need = target_len - len(src_vals)
        pad = src_vals[-need:] if need <= len(src_vals) else np.repeat(src_vals[-1], need)
        vals = np.concatenate([src_vals, pad])
    else:
        # If ever longer than target, truncate to target_len
        vals = src_vals[:target_len]

    return pd.Series(vals, index=greg_idx, name=series.name)


def to_gregorian_by_sequence_midpoints(series: pd.Series) -> pd.Series:
    """
    Reindex a 3-hourly midpoint series (times like 01:30, 04:30, …, 22:30)
    onto a Gregorian year by sequence, padding tail to full year length.
    - Keeps the value order; discards original 360_day dates.
    - Pads by copying the last 'need' midpoints (40 for 365d, 48 for 366d).
    """
    if series.empty:
        return series

    year = _infer_year_from_index_any(series.index)
    # Gregorian leap?
    is_leap = ((year % 4 == 0) and (year % 100 != 0)) or (year % 400 == 0)
    target_days = 366 if is_leap else 365
    target_len = target_days * 8  # 3-hourly → 8 midpoints per day

    # Build midpoint index: 01:30, 04:30, ..., 22:30
    start = pd.Timestamp(f"{year}-01-01 01:30")
    greg_idx = pd.date_range(start=start, periods=target_len, freq="3h")  # ends Dec-31 22:30

    vals = series.to_numpy()
    if len(vals) < target_len:
        need = target_len - len(vals)  # 40 (normal) or 48 (leap)
        pad = vals[-need:] if need <= len(vals) else np.repeat(vals[-1], need)
        vals = np.concatenate([vals, pad])
    else:
        vals = vals[:target_len]

    out = pd.Series(vals, index=greg_idx, name=series.name)
    return out

# ---- Calendar/Index robustness helpers ----
def _to_pandas_utc_index(idx: pd.Index) -> pd.DatetimeIndex:
    """
    Convert pandas/CFTimeIndex/iterable to tz-aware pandas.DatetimeIndex (UTC).
    """
    if isinstance(idx, pd.DatetimeIndex):
        return idx if idx.tz is not None else idx.tz_localize("UTC")
    to_dt = getattr(idx, "to_datetimeindex", None)
    if callable(to_dt):
        di = to_dt()
        return di if di.tz is not None else di.tz_localize("UTC")
    arr = np.array(idx).astype(str)
    di = pd.to_datetime(arr, errors="coerce", utc=True)
    if not isinstance(di, pd.DatetimeIndex) or di.isna().any():
        raise TypeError("Could not convert time index to pandas.DatetimeIndex")
    return di

def _as_utc_gregorian_midpoints(s: pd.Series) -> pd.Series:
    """
    Ensure a Gregorian 3-hour midpoint timeline with UTC tz.
    - If index is non-pandas (e.g., CFTimeIndex from 360_day), rebuild by sequence
      using your existing 'to_gregorian_by_sequence_midpoints' (keeps order).
    - Otherwise just ensure tz-aware UTC.
    """
    if not isinstance(s.index, pd.DatetimeIndex):
        s = to_gregorian_by_sequence_midpoints(s)
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = pd.to_datetime(s.index, utc=True)
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    return s


# ================================================================================



def _nc_magic(path: str) -> bytes:
    try:
        with open(path, "rb") as fh:
            return fh.read(8)
    except Exception:
        return b""

def _is_gzip_header(magic: bytes) -> bool:
    return magic.startswith(b"\x1f\x8b")

def _is_netcdf_magic(magic: bytes) -> bool:
    return magic.startswith(b"CDF") or magic == b"\x89HDF\r\n\x1a\n"

def _gunzip_inplace(path: str) -> None:
    p = pathlib.Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(p, "rb") as fin: data = fin.read()
    out = gzip.decompress(data)
    with open(tmp, "wb") as fout: fout.write(out)
    tmp.replace(p)

def _ensure_valid_netcdf(path: str) -> None:
    p = pathlib.Path(path)
    if not p.exists() or p.stat().st_size < 128:
        raise RuntimeError(f"bad file (missing/small): {p}")
    magic = _nc_magic(path)
    if _is_gzip_header(magic):
        _gunzip_inplace(path)
        magic = _nc_magic(path)
    if not _is_netcdf_magic(magic):
        head_txt = ""
        try:
            with open(path, "rb") as fh:
                head_txt = fh.read(256).decode("utf-8", "ignore")
        except Exception:
            pass
        raise RuntimeError(f"not netCDF after download: {p}, magic={magic!r}, head={head_txt[:120]!r}")

def _open_nc(nc_path: str, **kwargs) -> xr.Dataset:
    """
    Robust open:
      1) validate/gunzip if needed
      2) try default engine (netCDF4) with **kwargs
      3) fallback to engine='h5netcdf' with **kwargs
      4) if decode_times requested and both fail, try decode_times=False then xr.decode_cf(use_cftime=True)
    """
    _ensure_valid_netcdf(nc_path)
    try:
        return xr.open_dataset(nc_path, **kwargs)
    except Exception as e1:
        try:
            return xr.open_dataset(nc_path, engine="h5netcdf", **kwargs)
        except Exception as e2:
            # last shot: bypass CF time decoding then decode via cftime
            if kwargs.get("decode_times", False):
                try:
                    ds_raw = xr.open_dataset(nc_path, engine="h5netcdf", decode_times=False)
                    return xr.decode_cf(ds_raw, use_cftime=kwargs.get("use_cftime", True))
                except Exception as e3:
                    pass
            sz = pathlib.Path(nc_path).stat().st_size if pathlib.Path(nc_path).exists() else -1
            magic = _nc_magic(nc_path)
            raise RuntimeError(
                f"open failed for {nc_path} (size={sz}, magic={magic!r}). "
                f"netCDF4 error: {e1!r} ; h5netcdf error: {e2!r}"
            )



def _prepare_raw_frames_temp():
    # Directory containing NetCDF files (temperature variable: 'tas')
    #INPUT_DIR_temp = r"E:\CDS new data\RCP85\RCP85_tas"
    file_pattern_temp = os.path.join(INPUT_DIR_temp, "*.nc")
    nc_files_temp = sorted(glob.glob(file_pattern_temp))

    # List to collect per-year temperature DataFrames
    yearly_temp_dfs = []

    for nc_file in tqdm(nc_files_temp, desc="processing"):
        # Open NetCDF dataset and extract temperature
        dataset = _open_nc(nc_file)
        temp_k_series = dataset["tas"].squeeze().to_series()

        if SCENARIO_INPUT == "4.5":
            temp_k_series = to_gregorian_by_sequence(temp_k_series, freq_hours=3, last_hour=21)

        if temp_k_series.index.tz is None:
            temp_k_series.index = temp_k_series.index.tz_localize("UTC")  # make original times UTC


        # Convert from Kelvin to Celsius
        temp_c_series = temp_k_series - 273.15

        # Extract start year from first timestamp
        year = temp_c_series.index[0].year


        start_timestamp = temp_c_series.index[0]
        next_year_timestamp = pd.Timestamp(f"{year}-12-31 23:00:00", tz="UTC")

        # Append artificial point at next Jan 1 with same value as first timestamp
        #artificial_point = pd.Series([temp_c_series.iloc[0]], index=[next_year_timestamp])
        #temp_c_augmented = pd.concat([temp_c_series, artificial_point]).sort_index()

        # Interpolation index: every 30 minutes for full year span
        full_half_hour_index = pd.date_range(start=start_timestamp, end=next_year_timestamp, freq="30min")

        # Polynomial interpolation (order=7)
        temp_interp = temp_c_series.reindex(full_half_hour_index).interpolate("polynomial", order=7)

        # Boundary correction as in the notebook
        if len(temp_interp.dropna()) > 0:
            temp_interp.iloc[1:5] = temp_interp.iloc[6]
            temp_interp.iloc[-4:] = temp_interp.iloc[-5]

        # Keep only hourly data (i.e., where minute == 0)
        temp_hourly = temp_interp[temp_interp.index.minute == 0]

        # Drop the first hour (Jan 1 00:00)
        #temp_hourly = temp_hourly[temp_hourly.index >= (start_timestamp + pd.Timedelta(hours=1))]

        # Round values to 1 decimal place
        temp_hourly = temp_hourly.round(1)

        # Create yearly DataFrame and append to list
        df_temp_year = temp_hourly.rename("tas").to_frame()
        df_temp_year["year"] = year
        yearly_temp_dfs.append(df_temp_year)

    # Concatenate all years
    df_temp_all = pd.concat(yearly_temp_dfs)

    # Split into historical (2006–2024) and future (2025–2084)
    df_temp_hist = df_temp_all[df_temp_all["year"].between(2006, 2024)].drop(columns="year")
    df_temp_future = df_temp_all[df_temp_all["year"].between(2025, 2084)].drop(columns="year")

    #print(df_temp_hist.index.tz)
    #print(df_temp_future.index.tz)

    # Save to CSV in same directory as script
    #hist_csv_path = os.path.join(OUTPUT_DIR, "temperature_historical_2006_2024.csv")
    #uture_csv_path = os.path.join(OUTPUT_DIR, "temperature_future_2025_2084.csv")

    #df_temp_hist.to_csv(hist_csv_path)
    #df_temp_future.to_csv(future_csv_path)
    return df_temp_hist, df_temp_future



def _prepare_raw_frames_rh():
    # Directory containing NetCDF files (relative humidity variable: 'hurs')
    #INPUT_DIR_rh = r"E:\CDS new data\RCP85\RCP85_hurs"
    file_pattern_rh = os.path.join(INPUT_DIR_rh, "*.nc")
    nc_files_rh = sorted(glob.glob(file_pattern_rh))


    # List to collect per-year temperature DataFrames
    yearly_rh_dfs = []

    for nc_file in tqdm(nc_files_rh, desc="processing"):
        # Open NetCDF dataset and extract relative humidity
        dataset = _open_nc(nc_file)
        rh_series = dataset["hurs"].squeeze().to_series()

        if SCENARIO_INPUT == "4.5":
            rh_series = to_gregorian_by_sequence(rh_series, freq_hours=3, last_hour=21)

        if rh_series.index.tz is None:
            rh_series.index = rh_series.index.tz_localize("UTC")  # make original times UTC


        # Extract start year from first timestamp
        year = rh_series.index[0].year

        start_timestamp = rh_series.index[0]
        next_year_timestamp = pd.Timestamp(f"{year}-12-31 23:00:00", tz="UTC")


        # Interpolation index: every 30 minutes for full year span
        full_half_hour_index = pd.date_range(start=start_timestamp, end=next_year_timestamp, freq="30min")

        # Linear interpolation
        rh_interp = rh_series.reindex(full_half_hour_index).interpolate("linear")

        # Boundary correction as in the notebook
        if len(rh_interp.dropna()) > 0:
            #rh_interp.iloc[1:5] = rh_interp.iloc[6]
            rh_interp.iloc[-4:] = rh_interp.iloc[-5]

        # Keep only hourly data (i.e., where minute == 0)
        rh_hourly = rh_interp[rh_interp.index.minute == 0]

        # Round values to 1 decimal place
        rh_hourly = rh_hourly.round(0)

        # Create yearly DataFrame and append to list
        df_rh_year = rh_hourly.rename("hurs").to_frame()
        df_rh_year["year"] = year
        yearly_rh_dfs.append(df_rh_year)

    # Concatenate all years
    df_rh_all = pd.concat(yearly_rh_dfs)

    # Split into historical (2006–2024) and future (2025–2084)
    df_rh_hist = df_rh_all[df_rh_all["year"].between(2006, 2024)].drop(columns="year")
    df_rh_future = df_rh_all[df_rh_all["year"].between(2025, 2084)].drop(columns="year")

    #print(df_rh_hist.index.tz)
    #print(df_rh_future.index.tz)

    # Save to CSV in same directory as script
    #hist_csv_path = os.path.join(OUTPUT_DIR, "relative_humidity_historical_2006_2024.csv")
    #future_csv_path = os.path.join(OUTPUT_DIR, "relative_humidity_future_2025_2084.csv")

    #df_rh_hist.to_csv(hist_csv_path)
    #df_rh_future.to_csv(future_csv_path)
    return df_rh_hist, df_rh_future




def _prepare_raw_frames_ps():
    # Directory containing NetCDF files (pressure variable: 'ps')
    #INPUT_DIR_ps = r"E:\CDS new data\RCP85\RCP85_ps"
    file_pattern_ps = os.path.join(INPUT_DIR_ps, "*.nc")
    nc_files_ps = sorted(glob.glob(file_pattern_ps))


    # List to collect per-year temperature DataFrames
    yearly_ps_dfs = []

    for nc_file in tqdm(nc_files_ps, desc="processing"):
        # Open NetCDF dataset and extract pressure
        dataset = _open_nc(nc_file)
        ps_series = dataset["ps"].squeeze().to_series()

        if SCENARIO_INPUT == "4.5":
            ps_series = to_gregorian_by_sequence(ps_series, freq_hours=3, last_hour=21)

        if ps_series.index.tz is None:
            ps_series.index = ps_series.index.tz_localize("UTC")  # make original times UTC


        # Extract start year from first timestamp
        year = ps_series.index[0].year

        start_timestamp = ps_series.index[0]
        next_year_timestamp = pd.Timestamp(f"{year}-12-31 23:00:00", tz="UTC")


        # Interpolation index: every 30 minutes for full year span
        full_half_hour_index = pd.date_range(start=start_timestamp, end=next_year_timestamp, freq="30min")

        # Linear interpolation
        ps_interp = ps_series.reindex(full_half_hour_index).interpolate("linear")

        # Boundary correction as in the notebook
        if len(ps_interp.dropna()) > 0:
            #ps_interp.iloc[1:5] = ps_interp.iloc[6]
            ps_interp.iloc[-4:] = ps_interp.iloc[-5]

        # Keep only hourly data (i.e., where minute == 0)
        ps_hourly = ps_interp[ps_interp.index.minute == 0]

        # Round values to 1 decimal place
        ps_hourly = ps_hourly.round(0)

        # Create yearly DataFrame and append to list
        df_ps_year = ps_hourly.rename("ps").to_frame()
        df_ps_year["year"] = year
        yearly_ps_dfs.append(df_ps_year)

    # Concatenate all years
    df_ps_all = pd.concat(yearly_ps_dfs)

    # Split into historical (2006–2024) and future (2025–2084)
    df_ps_hist = df_ps_all[df_ps_all["year"].between(2006, 2024)].drop(columns="year")
    df_ps_future = df_ps_all[df_ps_all["year"].between(2025, 2084)].drop(columns="year")

    #print(df_ps_hist.index.tz)
    #print(df_ps_future.index.tz)

    # Save to CSV in same directory as script
    #hist_csv_path = os.path.join(OUTPUT_DIR, "pressure_historical_2006_2024.csv")
    #future_csv_path = os.path.join(OUTPUT_DIR, "pressure_future_2025_2084.csv")

    #df_ps_hist.to_csv(hist_csv_path)
    #df_ps_future.to_csv(future_csv_path)
    return df_ps_hist, df_ps_future




def _prepare_raw_frames_sfcWind():
    # Directory containing NetCDF files (windspeed variable: 'sfcWind')
    #INPUT_DIR_sfcWind = r"E:\CDS new data\RCP85\RCP85_sfcWind"
    file_pattern_sfcWind = os.path.join(INPUT_DIR_sfcWind, "*.nc")
    nc_files_sfcWind = sorted(glob.glob(file_pattern_sfcWind))


    # List to collect per-year temperature DataFrames
    yearly_sfcWind_dfs = []

    for nc_file in tqdm(nc_files_sfcWind, desc="processing"):
        # Open NetCDF dataset and extract windspeed
        dataset = _open_nc(nc_file)
        sfcWind_series = dataset["sfcWind"].squeeze().to_series()

        if SCENARIO_INPUT == "4.5":
            sfcWind_series = to_gregorian_by_sequence(sfcWind_series, freq_hours=3, last_hour=21)

        if sfcWind_series.index.tz is None:
            sfcWind_series.index = sfcWind_series.index.tz_localize("UTC")  # make original times UTC


        # Extract start year from first timestamp
        year = sfcWind_series.index[0].year

        start_timestamp = sfcWind_series.index[0]
        next_year_timestamp = pd.Timestamp(f"{year}-12-31 23:00:00", tz="UTC")


        # Interpolation index: every 30 minutes for full year span
        full_half_hour_index = pd.date_range(start=start_timestamp, end=next_year_timestamp, freq="30min")

        # Linear interpolation
        sfcWind_interp = sfcWind_series.reindex(full_half_hour_index).interpolate("linear")

        # Boundary correction as in the notebook
        if len(sfcWind_interp.dropna()) > 0:
            #sfcWind_interp.iloc[1:5] = sfcWind_interp.iloc[6]
            sfcWind_interp.iloc[-4:] = sfcWind_interp.iloc[-5]

        # Keep only hourly data (i.e., where minute == 0)
        sfcWind_hourly = sfcWind_interp[sfcWind_interp.index.minute == 0]

        # Round values to 1 decimal place
        sfcWind_hourly = sfcWind_hourly.round(1)

        # Create yearly DataFrame and append to list
        df_sfcWind_year = sfcWind_hourly.rename("sfcWind").to_frame()
        df_sfcWind_year["year"] = year
        yearly_sfcWind_dfs.append(df_sfcWind_year)

    # Concatenate all years
    df_sfcWind_all = pd.concat(yearly_sfcWind_dfs)

    # Split into historical (2006–2024) and future (2025–2084)
    df_sfcWind_hist = df_sfcWind_all[df_sfcWind_all["year"].between(2006, 2024)].drop(columns="year")
    df_sfcWind_future = df_sfcWind_all[df_sfcWind_all["year"].between(2025, 2084)].drop(columns="year")

    #print(df_sfcWind_hist.index.tz)
    #print(df_sfcWind_future.index.tz)

    # Save to CSV in same directory as script
    #hist_csv_path = os.path.join(OUTPUT_DIR, "windspeed_historical_2006_2024.csv")
    #future_csv_path = os.path.join(OUTPUT_DIR, "windspeed_future_2025_2084.csv")

    #df_sfcWind_hist.to_csv(hist_csv_path)
    #df_sfcWind_future.to_csv(future_csv_path)
    return df_sfcWind_hist, df_sfcWind_future






def _prepare_raw_frames_uas():
    # Directory containing NetCDF files (uWind variable: 'uas')
    #INPUT_DIR_uas = r"E:\CDS new data\RCP85\RCP85_uas"
    file_pattern_uas = os.path.join(INPUT_DIR_uas, "*.nc")
    nc_files_uas = sorted(glob.glob(file_pattern_uas))


    # List to collect per-year temperature DataFrames
    yearly_uas_dfs = []

    for nc_file in tqdm(nc_files_uas, desc="processing"):
        # Open NetCDF dataset and extract uWind
        dataset = _open_nc(nc_file)
        uas_series = dataset["uas"].squeeze().to_series()

        if SCENARIO_INPUT == "4.5":
            uas_series = to_gregorian_by_sequence(uas_series, freq_hours=6, last_hour=18)

        if uas_series.index.tz is None:
            uas_series.index = uas_series.index.tz_localize("UTC")  # make original times UTC

        # Extract start year from first timestamp
        year = uas_series.index[0].year

        start_timestamp = uas_series.index[0]
        next_year_timestamp = pd.Timestamp(f"{year}-12-31 23:00:00", tz="UTC")


        # Interpolation index: every 30 minutes for full year span
        full_half_hour_index = pd.date_range(start=start_timestamp, end=next_year_timestamp, freq="30min")

        # Linear interpolation
        uas_interp = uas_series.reindex(full_half_hour_index).interpolate("linear")

        # Boundary correction as in the notebook
        if len(uas_interp.dropna()) > 0:
            #uas_interp.iloc[1:5] = uas_interp.iloc[6]
            uas_interp.iloc[-10:] = uas_interp.iloc[-11]

        # Keep only hourly data (i.e., where minute == 0)
        uas_hourly = uas_interp[uas_interp.index.minute == 0]

        # Round values to 3 decimal place
        uas_hourly = uas_hourly.round(3)

        # Create yearly DataFrame and append to list
        df_uas_year = uas_hourly.rename("uas").to_frame()
        df_uas_year["year"] = year
        yearly_uas_dfs.append(df_uas_year)

    # Concatenate all years
    df_uas_all = pd.concat(yearly_uas_dfs)

    # Split into historical (2006–2024) and future (2025–2084)
    df_uas_hist = df_uas_all[df_uas_all["year"].between(2006, 2024)].drop(columns="year")
    df_uas_future = df_uas_all[df_uas_all["year"].between(2025, 2084)].drop(columns="year")

    #print(df_uas_hist.index.tz)
    #print(df_uas_future.index.tz)

    # Save to CSV in same directory as script
    #hist_csv_path = os.path.join(OUTPUT_DIR, "uWind_historical_2006_2024.csv")
    #future_csv_path = os.path.join(OUTPUT_DIR, "uWind_future_2025_2084.csv")

    #df_uas_hist.to_csv(hist_csv_path)
    #df_uas_future.to_csv(future_csv_path)
    return df_uas_hist, df_uas_future




def _prepare_raw_frames_vas():
    # Directory containing NetCDF files (vWind variable: 'vas')
    #INPUT_DIR_vas = r"E:\CDS new data\RCP85\RCP85_vas"
    file_pattern_vas = os.path.join(INPUT_DIR_vas, "*.nc")
    nc_files_vas = sorted(glob.glob(file_pattern_vas))


    # List to collect per-year temperature DataFrames
    yearly_vas_dfs = []

    for nc_file in tqdm(nc_files_vas, desc="processing"):
        # Open NetCDF dataset and extract vWind
        dataset = _open_nc(nc_file)
        vas_series = dataset["vas"].squeeze().to_series()

        if SCENARIO_INPUT == "4.5":
            vas_series = to_gregorian_by_sequence(vas_series, freq_hours=6, last_hour=18)

        if vas_series.index.tz is None:
            vas_series.index = vas_series.index.tz_localize("UTC")  # make original times UTC

        # Extract start year from first timestamp
        year = vas_series.index[0].year

        start_timestamp = vas_series.index[0]
        next_year_timestamp = pd.Timestamp(f"{year}-12-31 23:00:00", tz="UTC")


        # Interpolation index: every 30 minutes for full year span
        full_half_hour_index = pd.date_range(start=start_timestamp, end=next_year_timestamp, freq="30min")

        # Linear interpolation
        vas_interp = vas_series.reindex(full_half_hour_index).interpolate("linear")

        # Boundary correction as in the notebook
        if len(vas_interp.dropna()) > 0:
            #vas_interp.iloc[1:5] = vas_interp.iloc[6]
            vas_interp.iloc[-10:] = vas_interp.iloc[-11]

        # Keep only hourly data (i.e., where minute == 0)
        vas_hourly = vas_interp[vas_interp.index.minute == 0]

        # Round values to 3 decimal place
        vas_hourly = vas_hourly.round(3)

        # Create yearly DataFrame and append to list
        df_vas_year = vas_hourly.rename("vas").to_frame()
        df_vas_year["year"] = year
        yearly_vas_dfs.append(df_vas_year)

    # Concatenate all years
    df_vas_all = pd.concat(yearly_vas_dfs)

    # Split into historical (2006–2024) and future (2025–2084)
    df_vas_hist = df_vas_all[df_vas_all["year"].between(2006, 2024)].drop(columns="year")
    df_vas_future = df_vas_all[df_vas_all["year"].between(2025, 2084)].drop(columns="year")

    #print(df_vas_hist.index.tz)
    #print(df_vas_future.index.tz)

    # Save to CSV in same directory as script
    #hist_csv_path = os.path.join(OUTPUT_DIR, "vWind_historical_2006_2024.csv")
    #future_csv_path = os.path.join(OUTPUT_DIR, "vWind_future_2025_2084.csv")

    #df_vas_hist.to_csv(hist_csv_path)
    #df_vas_future.to_csv(future_csv_path)
    return df_vas_hist, df_vas_future


def _prepare_raw_frames_rsds():
    file_pattern_rsds = os.path.join(INPUT_DIR_rsds, "*.nc")
    nc_files_rsds = sorted(glob.glob(file_pattern_rsds))

    yearly_rsds_dfs = []

    for nc_file in tqdm(nc_files_rsds, desc="processing"):
        ds = _open_nc(nc_file, decode_times=True, use_cftime=True)
        rsds_series = ds["rsds"].squeeze().to_series()  # 3-hour midpoints

        # Robust calendar normalization (RCP85/26 CFTimeIndex; RCP45 360_day)
        rsds_series = _as_utc_gregorian_midpoints(rsds_series)

        # Site (single cell subset as in your inputs)
        lat = ds["lat"].isel(rlat=0, rlon=0).item()
        lon = ds["lon"].isel(rlat=0, rlon=0).item()

        year = rsds_series.index[0].year
        full_hourly = pd.date_range(
            f"{year}-01-01 00:00", f"{year}-12-31 23:00", freq="1h", tz="UTC"
        )

        # Solar geometry & extraterrestrial irradiance
        solpos = pvlib.solarposition.get_solarposition(full_hourly, lat, lon, method="nrel_numpy")
        cos_theta = np.cos(np.radians(solpos["apparent_zenith"]))
        cos_theta[cos_theta < 0] = 0.0

        h0_dni = pvlib.irradiance.get_extra_radiation(full_hourly.dayofyear.values)
        h0_hor = h0_dni * cos_theta
        h0 = pd.Series(h0_hor, index=full_hourly)

        # Allocate each 3-hour mean to its three hours energy-conservatively
        ghi_hourly = pd.Series(np.nan, index=full_hourly, dtype=float)
        for t_mid, ghi_mean in rsds_series.items():
            hours = pd.date_range(
                t_mid - pd.Timedelta(hours=1.5),
                t_mid + pd.Timedelta(hours=1.5) - pd.Timedelta(hours=1),
                freq="1h",
                tz="UTC",
            )
            h0_slice = h0.loc[hours]
            if h0_slice.sum() == 0:
                ghi_hourly.loc[hours] = 0.0
            else:
                weights = h0_slice / h0_slice.sum()
                ghi_hourly.loc[hours] = ghi_mean * 3.0 * weights  # W m-2

        ghi_hourly = ghi_hourly.fillna(0.0).round(1)

        df_year = ghi_hourly.rename("rsds").to_frame()
        df_year["year"] = year
        yearly_rsds_dfs.append(df_year)

    df_rsds_all = pd.concat(yearly_rsds_dfs)
    df_rsds_hist = df_rsds_all[df_rsds_all["year"].between(2006, 2024)].drop(columns="year")
    df_rsds_future = df_rsds_all[df_rsds_all["year"].between(2025, 2084)].drop(columns="year")



    #print(df_rsds_hist.index.tz)
    #print(df_rsds_future.index.tz)

    # Save to CSV in same directory as script
    #hist_csv_path = os.path.join(OUTPUT_DIR, " Solar Radiation_historical_2006_2024.csv")
    #future_csv_path = os.path.join(OUTPUT_DIR, " Solar Radiation_future_2025_2084.csv")

    #df_rsds_hist.to_csv(hist_csv_path)
    #df_rsds_future.to_csv(future_csv_path)
    return df_rsds_hist, df_rsds_future

def _prepare_raw_frames_pr():
    file_pattern_pr = os.path.join(INPUT_DIR_pr, "*.nc")
    nc_files_pr = sorted(glob.glob(file_pattern_pr))

    yearly_pr_dfs = []

    for nc_file in tqdm(nc_files_pr, desc="processing"):
        ds = _open_nc(nc_file, decode_times=True, use_cftime=True)
        pr_series = ds["pr"].squeeze().to_series()  # kg m-2 s-1 (3-hour mean rate)

        # Robust calendar normalization (RCP85/26 CFTimeIndex; RCP45 360_day)
        pr_series = _as_utc_gregorian_midpoints(pr_series)

        year = pr_series.index[0].year
        full_hourly = pd.date_range(
            f"{year}-01-01 00:00", f"{year}-12-31 23:00", freq="1h", tz="UTC"
        )

        pr_hourly = pd.Series(index=full_hourly, dtype=float)

        # Distribute each 3-hour mean rate as hourly totals (replicate)
        for t_mid, pr_rate in pr_series.items():
            pr_mm = pr_rate * 3600.0  # 1 hour total in mm (kg m-2)
            hours = pd.date_range(
                t_mid - pd.Timedelta(hours=1.5),
                t_mid + pd.Timedelta(hours=1.5) - pd.Timedelta(hours=1),
                freq="1h",
                tz="UTC",
            )
            pr_hourly.loc[hours] = pr_mm

        pr_hourly = pr_hourly.fillna(0.0).round(2)

        df_year = pr_hourly.rename("pr").to_frame()
        df_year["year"] = year
        yearly_pr_dfs.append(df_year)

    df_pr_all = pd.concat(yearly_pr_dfs)
    df_pr_hist = df_pr_all[df_pr_all["year"].between(2006, 2024)].drop(columns="year")
    df_pr_future = df_pr_all[df_pr_all["year"].between(2025, 2084)].drop(columns="year")


    #print(df_pr_hist.index.tz)
    #print(df_pr_future.index.tz)

    # save
    #hist_csv_path   = os.path.join(OUTPUT_DIR, "precipitation_historical_2006_2024.csv")
    #future_csv_path = os.path.join(OUTPUT_DIR, "precipitation_future_2025_2084.csv")

    #df_pr_hist.to_csv(hist_csv_path)
    #df_pr_future.to_csv(future_csv_path)
    print("NetCDF file processing done.")
    return df_pr_hist, df_pr_future





def _find_header_and_skiprows(path: Path) -> Tuple[list[str], int]:
    with path.open("r", encoding="latin1") as fh:
        lines = fh.readlines()
    hdr_idx = next(i for i, line in enumerate(lines) if line.lstrip().startswith("# STN"))
    header_line = lines[hdr_idx].lstrip().lstrip("#").strip()
    names = [c.strip() for c in header_line.split(",")]
    skiprows = hdr_idx + 2
    return names, skiprows


def _read_one(path: Path) -> pd.DataFrame:
    START = pd.Timestamp("2006-01-01 00:00", tz="UTC")
    END   = pd.Timestamp("2024-12-31 23:00", tz="UTC")
    names, skiprows = _find_header_and_skiprows(path)
    use = ["YYYYMMDD", "HH", "T", "U", "P", "FH", "DD", "Q", "RH"]
    df = pd.read_csv(path, sep=",", header=None, names=names, usecols=use, skiprows=skiprows, engine="python", encoding="latin1", skipinitialspace=True, na_values=["", " ", "NA"],)
    ymd = pd.to_datetime(pd.to_numeric(df["YYYYMMDD"], errors="coerce").astype("Int64"), format="%Y%m%d", errors="coerce")
    hh_raw = pd.to_numeric(df["HH"], errors="coerce").astype("Int64")
    inc_day = (hh_raw == 24).fillna(False).astype(int)
    hour = hh_raw.where(hh_raw != 24, 0).astype("Int64").fillna(0)
    ts = ymd + pd.to_timedelta(hour.astype(int), unit="h") + pd.to_timedelta(inc_day, unit="D")
    ts = ts.dt.tz_localize("UTC")
    temp_c = (pd.to_numeric(df["T"], errors="coerce") * 0.1).round(1)
    rel_humidity = (pd.to_numeric(df["U"], errors="coerce")).round(1)
    pressure = (pd.to_numeric(df["P"], errors="coerce") * 10).round(1)
    wind_speed = (pd.to_numeric(df["FH"], errors="coerce") * 0.1).round(1)
    wind_direction = pd.to_numeric(df["DD"], errors="coerce")
    sol_rad = (pd.to_numeric(df["Q"], errors="coerce") * 2.7778).round(1)
    precipitation = pd.to_numeric(df["RH"], errors="coerce").where(lambda s: s <= 0, lambda s: s * 0.1).mask(lambda s: s == -1, 0.03).round(2)
    out = pd.DataFrame({"timestamp": ts, "tas": temp_c, "hurs": rel_humidity, "ps": pressure, "sfcWind": wind_speed, "DD": wind_direction, "rsds": sol_rad, "pr": precipitation})
    out = out.dropna(subset=["timestamp"]).set_index("timestamp", drop=True).sort_index()
    out = out.loc[(out.index >= START) & (out.index <= END)]
    out = out[~out.index.duplicated(keep="first")]
    return out


def compute_wind_UV(df_wind_obr: pd.DataFrame) -> pd.DataFrame:
    df = df_wind_obr.copy()
    df["sfcWind"] = pd.to_numeric(df["sfcWind"], errors="coerce").astype("float64")
    df["DD"] = pd.to_numeric(df["DD"], errors="coerce").astype("float64")

    calm = df["DD"] == 0
    df.loc[calm, "sfcWind"] = 0.0

    var = df["DD"] == 990
    var_light = var & (df["sfcWind"] < 0.5)
    df.loc[var_light, ["sfcWind", "DD"]] = (0.0, 0.0)

    var_strong = var & (df["sfcWind"] >= 0.5)

    dd_prev = df["DD"].shift(1)
    dd_next = df["DD"].shift(-1)
    dd_prev = dd_prev.where(~dd_prev.isin([0, 990]))
    dd_next = dd_next.where(~dd_next.isin([0, 990]))

    prev_rad = np.deg2rad((dd_prev % 360).astype(float))
    next_rad = np.deg2rad((dd_next % 360).astype(float))

    sin_sum = np.where(dd_prev.notna(), np.sin(prev_rad), 0.0) + np.where(dd_next.notna(), np.sin(next_rad), 0.0)
    cos_sum = np.where(dd_prev.notna(), np.cos(prev_rad), 0.0) + np.where(dd_next.notna(), np.cos(next_rad), 0.0)

    has_prev_or_next = dd_prev.notna() | dd_next.notna()
    circ_mean_deg = ((np.degrees(np.arctan2(sin_sum, cos_sum)) + 360.0) % 360.0).round(0)
    circ_mean_series = pd.Series(circ_mean_deg, index=df.index)

    impute_mask = var_strong & has_prev_or_next
    df.loc[impute_mask, "DD"] = circ_mean_series.loc[impute_mask]

    still_var = df["DD"] == 990
    df.loc[still_var, ["sfcWind", "DD"]] = (0.0, 0.0)

    df["DD"] = df["DD"] % 360.0

    from metpy.units import units
    import metpy.calc as mpcalc

    speed_q = (df["sfcWind"].to_numpy(dtype=float) * units("m/s"))
    dir_q = (df["DD"].to_numpy(dtype=float) * units.degree)

    u_q, v_q = mpcalc.wind_components(speed_q, dir_q)
    df["uas"] = u_q.to("m/s").m
    df["vas"] = v_q.to("m/s").m

    df["uas"] = df["uas"].round(3)
    df["vas"] = df["vas"].round(3)
    df.index.name = "timestamp"

    return df[["sfcWind", "DD", "uas", "vas"]]




def load_observed_panels_from_s3() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame,
                                                   pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Download observed TXT files from S3 and build the per-variable hourly DataFrames
    required by the MBCn step.
    """
    from pathlib import Path
    import pandas as pd

    #Main_path = Path(r"E:\Observational Historical Weather Data")
    START = pd.Timestamp("2006-01-01 00:00", tz="UTC")
    END   = pd.Timestamp("2024-12-31 23:00", tz="UTC")

    files = [Path(p) for p in prepare_observed_files()]
    frames = [_read_one(p) for p in files]
    df_all = pd.concat(frames).sort_index()
    df_all = df_all.loc[(df_all.index >= START) & (df_all.index <= END)]

    df_temp_obr = df_all[["tas"]]
    df_rh_obr = df_all[["hurs"]]
    df_ps_obr = df_all[["ps"]]
    df_pr_obr = df_all[["pr"]]
    df_rsds_obr = df_all[["rsds"]]
    df_sfcWind_obr = df_all[["sfcWind"]]

    df_Wind_obr = df_all[["sfcWind", "DD"]]
    df_Wind_Components = compute_wind_UV(df_Wind_obr)

    df_uas_obr = df_Wind_Components[["uas"]]
    df_vas_obr = df_Wind_Components[["vas"]]

    #obr_csv_path = os.path.join(Main_path, "Temperature_obr_2006_2024.csv")
    #df_temp_obr.to_csv(obr_csv_path)

    #obr_csv_path = os.path.join(Main_path, "Relative_Humidity_obr_2006_2024.csv")
    #df_rh_obr.to_csv(obr_csv_path)

    #obr_csv_path = os.path.join(Main_path, "Pressure_obr_2006_2024.csv")
    #df_ps_obr.to_csv(obr_csv_path)

    #obr_csv_path = os.path.join(Main_path, "Precipitation_obr_2006_2024.csv")
    #df_pr_obr.to_csv(obr_csv_path)

    #obr_csv_path = os.path.join(Main_path, "Solar_Radiation_obr_2006_2024.csv")
    #df_rsds_obr.to_csv(obr_csv_path)

    #obr_csv_path = os.path.join(Main_path, "Wind_speed_obr_2006_2024.csv")
    #df_sfcWind_obr.to_csv(obr_csv_path)

    #obr_csv_path = os.path.join(Main_path, "uas_obr_2006_2024.csv")
    #df_uas_obr.to_csv(obr_csv_path)

    #obr_csv_path = os.path.join(Main_path, "vas_obr_2006_2024.csv")
    #df_vas_obr.to_csv(obr_csv_path)

    return (df_temp_obr, df_rh_obr, df_ps_obr, df_pr_obr, df_rsds_obr, df_sfcWind_obr, df_uas_obr, df_vas_obr)




def _ensure_single_col(df: pd.DataFrame, expected_name: str) -> pd.DataFrame:
    if df is None:
        raise ValueError(f"Missing DataFrame for {expected_name}.")
    if isinstance(df, pd.Series):
        df = df.to_frame(name=expected_name)
    if df.shape[1] != 1:
        if expected_name in df.columns:
            df = df[[expected_name]]
        else:
            # take first column but rename so downstream code is stable
            df = df.iloc[:, [0]].copy()
            df.columns = [expected_name]
    else:
        df = df.copy()
        df.columns = [expected_name]
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(f"Index of {expected_name} must be a DatetimeIndex.")
    return df


def _build_panel(
    df_temp: pd.DataFrame,
    df_rh: pd.DataFrame,
    df_ps: pd.DataFrame,
    df_wind: pd.DataFrame,
) -> pd.DataFrame:
    tas = _ensure_single_col(df_temp, "tas")
    ps = _ensure_single_col(df_ps, "ps")
    sfcWind = _ensure_single_col(df_wind, "sfcWind")
    hurs = _ensure_single_col(df_rh, "hurs")

    panel = tas.join([hurs, ps, sfcWind], how="inner")
    # Safety: sort and drop obvious NA rows
    panel = panel.sort_index().dropna(how="any")
    return panel




def _write_panel_csv(df: pd.DataFrame, path: Path) -> None:
    """Write panel as CSV with 'timestamp' column for R. Timestamps are UTC-naive ISO."""
    REQUIRED_MBC_COLS = ["tas", "hurs", "ps", "sfcWind"]
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Panel index must be a DatetimeIndex.")
    # Ensure UTC tz-aware then drop tz to make it naive
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    ts_naive = idx.tz_localize(None)  # <— key change

    out = df[REQUIRED_MBC_COLS].copy()
    out.insert(0, "timestamp", ts_naive)  # let pandas keep datetime64[ns] (naive)
    out.to_csv(path, index=False)



def _read_panel_csv(path: Path, index_like: pd.DatetimeIndex) -> pd.DataFrame:
    """Read CSV produced by the R worker; return DataFrame with UTC DatetimeIndex and required columns."""
    REQUIRED_MBC_COLS = ["tas", "hurs", "ps", "sfcWind"]
    df = pd.read_csv(path)
    if "timestamp" not in df.columns:
        raise ValueError(f"{path} missing 'timestamp' column")
    ts = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop(columns=["timestamp"])
    # ensure expected columns/order
    missing = [c for c in REQUIRED_MBC_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    df = df[REQUIRED_MBC_COLS]
    # reindex defensively to original length if equal; else align by position min length
    if len(df) != len(index_like):
        n = min(len(df), len(index_like))
        df = df.iloc[:n, :].copy()
        ts = ts[:n]
    df.index = ts
    df.index.name = index_like.name or "timestamp"
    return df

def _run_mbcn_external(
    oc: pd.DataFrame,
    mc: pd.DataFrame,
    mp: pd.DataFrame,
    *,
    iter_max: int,
    rscript: str | None = None,
    worker_path: Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Call external R worker for MBCn and return (mc_bc, mp_bc).
    Uses --key=value style for ALL args so optparse never drops values.
    """
    rscript = rscript or os.getenv("RSCRIPT", "Rscript")
    worker_path = worker_path or Path(__file__).with_name("mbcn_worker.R")
    if not Path(worker_path).exists():
        raise FileNotFoundError(f"R worker not found: {worker_path}")

    with tempfile.TemporaryDirectory(prefix="mbcn_") as tmpd:
        tmp = Path(tmpd)
        oc_csv = tmp / "oc.csv"
        mc_csv = tmp / "mc.csv"
        mp_csv = tmp / "mp.csv"
        out_c  = tmp / "mc_bc.csv"
        out_p  = tmp / "mp_bc.csv"

        _write_panel_csv(oc, oc_csv)
        _write_panel_csv(mc, mc_csv)
        _write_panel_csv(mp, mp_csv)

        cmd = [
            rscript, str(worker_path),
            f"--oc={oc_csv}",
            f"--mc={mc_csv}",
            f"--mp={mp_csv}",
            f"--iter-max={int(iter_max)}",
            f"--out-c={out_c}",
            f"--out-p={out_p}",
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "MBCn R worker failed (exit {}).\nSTDERR:\n{}\nSTDOUT:\n{}".format(
                    proc.returncode, proc.stderr, proc.stdout
                )
            )

        mc_bc = _read_panel_csv(out_c, mc.index)
        mp_bc = _read_panel_csv(out_p, mp.index)
        return mc_bc, mp_bc





def mbcn_bias_correct_monthly(
    obs_panel: pd.DataFrame,
    hist_panel: pd.DataFrame,
    fut_panel: pd.DataFrame,
    *,
    iter_max: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply monthly MBCn via external R script. Returns (hist_bc_panel, fut_bc_panel)."""
    REQUIRED_MBC_COLS = ["tas", "hurs", "ps", "sfcWind"]
    for name, df in {"obs": obs_panel, "hist": hist_panel, "future": fut_panel}.items():
        missing = [c for c in REQUIRED_MBC_COLS if c not in df.columns]
        if missing:
            raise KeyError(f"{name} panel missing columns: {missing}")

    hist_out_chunks: list[pd.DataFrame] = []
    fut_out_chunks: list[pd.DataFrame] = []

    for month in range(1, 13):
        oc = obs_panel.loc[obs_panel.index.month == month, REQUIRED_MBC_COLS].dropna(how="any")
        mc = hist_panel.loc[hist_panel.index.month == month, REQUIRED_MBC_COLS].dropna(how="any")
        mp = fut_panel.loc[fut_panel.index.month == month, REQUIRED_MBC_COLS].dropna(how="any")

        if len(oc) == 0 or len(mc) == 0 or len(mp) == 0:
            if len(mc): hist_out_chunks.append(mc)
            if len(mp): fut_out_chunks.append(mp)
            continue

        try:
            mc_bc, mp_bc = _run_mbcn_external(
                oc, mc, mp,
                iter_max=iter_max,
                rscript=os.getenv("RSCRIPT", "Rscript"),
                worker_path=Path(__file__).with_name("mbcn_worker.R"),
            )
        except Exception as e:
            import warnings
            warnings.warn(f"MBCn (R worker) failed for month={month}: {e}. Passing raw values.")
            hist_out_chunks.append(mc)
            fut_out_chunks.append(mp)
            continue

        # keep order/columns
        hist_out_chunks.append(mc_bc)
        fut_out_chunks.append(mp_bc)

    hist_bc = pd.concat(hist_out_chunks).sort_index()
    fut_bc  = pd.concat(fut_out_chunks).sort_index()

    for df in (hist_bc, fut_bc):
        if "hurs" in df: df["hurs"] = df["hurs"].clip(0.0, 100.0)
        if "ps" in df:   df["ps"]   = df["ps"].clip(lower=0.0)
        if "sfcWind" in df: df["sfcWind"] = df["sfcWind"].clip(lower=0.0)

    return hist_bc, fut_bc


def run_mbcn_for_all_variables(
    *,
    # Required (Celsius, %, Pa, m/s) — time index must be hourly DatetimeIndex
    df_temp_hist: pd.DataFrame,
    df_temp_future: pd.DataFrame,
    df_temp_obr: pd.DataFrame,
    df_rh_hist: pd.DataFrame,
    df_rh_future: pd.DataFrame,
    df_rh_obr: pd.DataFrame,
    df_ps_hist: pd.DataFrame,
    df_ps_future: pd.DataFrame,
    df_ps_obr: pd.DataFrame,
    df_sfcWind_hist: pd.DataFrame,
    df_sfcWind_future: pd.DataFrame,
    df_sfcWind_obr: pd.DataFrame,
    iter_max: int = 30,
) -> Dict[str, pd.DataFrame]:
    """Runs monthly MBCn and returns dict of per-variable corrected DataFrames."""
    # Build aligned panels
    obs_panel = _build_panel(
        _ensure_single_col(df_temp_obr, "tas"),
        _ensure_single_col(df_rh_obr, "hurs"),
        _ensure_single_col(df_ps_obr, "ps"),
        _ensure_single_col(df_sfcWind_obr, "sfcWind"),
    )

    hist_panel = _build_panel(
        _ensure_single_col(df_temp_hist, "tas"),
        _ensure_single_col(df_rh_hist, "hurs"),
        _ensure_single_col(df_ps_hist, "ps"),
        _ensure_single_col(df_sfcWind_hist, "sfcWind"),
    )

    fut_panel = _build_panel(
        _ensure_single_col(df_temp_future, "tas"),
        _ensure_single_col(df_rh_future, "hurs"),
        _ensure_single_col(df_ps_future, "ps"),
        _ensure_single_col(df_sfcWind_future, "sfcWind"),
    )

    hist_bc_panel, fut_bc_panel = mbcn_bias_correct_monthly(
        obs_panel, hist_panel, fut_panel, iter_max=iter_max
    )

    # Split per-variable, keep original column names & units
    outputs = {
        "df_temp_hist_bc": hist_bc_panel[["tas"]].rename(columns={"tas": "tas"}),
        "df_temp_future_bc": fut_bc_panel[["tas"]].rename(columns={"tas": "tas"}),
        "df_rh_hist_bc": hist_bc_panel[["hurs"]].rename(columns={"hurs": "hurs"}),
        "df_rh_future_bc": fut_bc_panel[["hurs"]].rename(columns={"hurs": "hurs"}),
        "df_ps_hist_bc": hist_bc_panel[["ps"]].rename(columns={"ps": "ps"}),
        "df_ps_future_bc": fut_bc_panel[["ps"]].rename(columns={"ps": "ps"}),
        "df_sfcWind_hist_bc": hist_bc_panel[["sfcWind"]].rename(columns={"sfcWind": "sfcWind"}),
        "df_sfcWind_future_bc": fut_bc_panel[["sfcWind"]].rename(columns={"sfcWind": "sfcWind"}),
    }

    return outputs


def _ensure_ts_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Index must be a pandas.DatetimeIndex.")
    idx = df.index
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")

def _to_one_series(df: pd.DataFrame, prefer: str) -> pd.Series:
    if prefer in df.columns:
        s = df[prefer]
    elif df.shape[1] == 1:
        s = df.iloc[:, 0]
        s.name = prefer  # normalize name
    else:
        raise KeyError(f"Expected column '{prefer}' not found and multiple columns present: {list(df.columns)}")
    s = pd.to_numeric(s, errors="coerce")
    s.index = _ensure_ts_index(df)
    return s.dropna()

def _write_series_csv(series: pd.Series, path: Path) -> None:
    """Write 'timestamp,value' for R. Timestamps are UTC-naive."""
    idx = _ensure_ts_index(series.to_frame())  # returns UTC tz-aware DatetimeIndex
    ts_naive = idx.tz_convert("UTC").tz_localize(None)  # <— key change
    df = pd.DataFrame({
        "timestamp": ts_naive,
        "value": pd.to_numeric(series, errors="coerce").astype(float).to_numpy()
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _read_series_csv(path: Path, index_like: pd.DatetimeIndex) -> pd.Series:
    """Read worker CSV back; align length by min(#rows, #index_like)."""
    df = pd.read_csv(path)
    if df.empty:
        return pd.Series(dtype=float, name="value", index=index_like)
    if "timestamp" not in df.columns or "value" not in df.columns:
        raise ValueError(f"{path} must contain 'timestamp' and 'value' columns")
    ts = pd.to_datetime(df["timestamp"], utc=True)
    vals = pd.to_numeric(df["value"], errors="coerce")
    n = min(len(ts), len(index_like))
    out = pd.Series(vals.iloc[:n].to_numpy(), index=ts.iloc[:n], name="value")
    return out

# ---------- R QDM bridge ----------

def _run_qdm_external(
    hist: pd.Series,
    fut: pd.Series,
    obs: pd.Series,
    *,
    ratio: bool,
    rscript: str | None = None,
    worker: Path | None = None
) -> Tuple[pd.Series, pd.Series]:
    rscript = rscript or os.getenv("RSCRIPT", "Rscript")
    worker = worker or Path(__file__).with_name("qdm_worker.R")
    if not Path(worker).exists():
        raise FileNotFoundError(f"R worker not found: {worker}")

    with tempfile.TemporaryDirectory(prefix="qdm_") as tmpd:
        tmp = Path(tmpd)
        x_csv = tmp / "hist.csv"
        z_csv = tmp / "fut.csv"
        y_csv = tmp / "obs.csv"
        out_h = tmp / "hist_bc.csv"
        out_p = tmp / "fut_bc.csv"

        _write_series_csv(hist, x_csv)
        _write_series_csv(fut,  z_csv)
        _write_series_csv(obs,  y_csv)

        cmd = [
            rscript, str(worker),
            f"--hist={x_csv}",
            f"--fut={z_csv}",
            f"--obs={y_csv}",
            f"--ratio={'true' if ratio else 'false'}",
            f"--out-h={out_h}",
            f"--out-p={out_p}",
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "QDM R worker failed (exit {}).\nSTDERR:\n{}\nSTDOUT:\n{}".format(
                    proc.returncode, proc.stderr, proc.stdout
                )
            )

        hist_bc = _read_series_csv(out_h, hist.index)
        fut_bc  = _read_series_csv(out_p, fut.index)
        return hist_bc, fut_bc



# ---------- Daylight helper for RSDS ----------

def _daylight_mask(index: pd.DatetimeIndex, lat: float, lon: float, elev_thresh_deg: float = 0.0) -> pd.Series:
    """RSDS QDM should ignore nights; returns boolean mask aligned to 'index'."""
    # _ensure_ts_index expects a DataFrame; it returns a UTC-aware DatetimeIndex
    idx_utc = _ensure_ts_index(pd.DataFrame(index=index, data={"_": 0}))  # returns DatetimeIndex
    sp = pvlib.solarposition.get_solarposition(idx_utc, lat, lon, method="nrel_numpy")
    return (sp["apparent_elevation"] > float(elev_thresh_deg)).reindex(idx_utc)


# ---------- Public QDM functions (monthly) ----------

def qdm_rsds_external_monthly(
    df_rsds_hist: pd.DataFrame,
    df_rsds_future: pd.DataFrame,
    df_rsds_obr: pd.DataFrame,
    lat: float,
    lon: float,
    *,
    use_ratio: bool = False,
    elev_thresh_deg: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly QDM for RSDS with daylight masking; returns (hist_bc, future_bc) DataFrames."""
    h = _to_one_series(df_rsds_hist, "rsds")
    f = _to_one_series(df_rsds_future, "rsds")
    o = _to_one_series(df_rsds_obr, "rsds")

    hist_parts, fut_parts = [], []

    for m in range(1, 13):
        Xm = h[h.index.month == m]
        Yo = o[o.index.month == m]
        Zp = f[f.index.month == m]
        if Xm.empty and Zp.empty:
            continue

        # Daylight-only calibration & projection
        mX = _daylight_mask(Xm.index, lat, lon, elev_thresh_deg) if not Xm.empty else pd.Series(dtype=bool)
        mY = _daylight_mask(Yo.index, lat, lon, elev_thresh_deg) if not Yo.empty else pd.Series(dtype=bool)
        mZ = _daylight_mask(Zp.index, lat, lon, elev_thresh_deg) if not Zp.empty else pd.Series(dtype=bool)

        # Align calibration on common timestamps and daylight
        idx_cal = Xm.index.intersection(Yo.index)
        idx_day = idx_cal[mX.reindex(idx_cal, fill_value=False) & mY.reindex(idx_cal, fill_value=False)]
        X_day = Xm.loc[idx_day]
        Y_day = Yo.loc[idx_day]
        Z_day = Zp.loc[mZ[mZ].index] if not Zp.empty else pd.Series(dtype=float)

        # Not enough calibration → passthrough with night=0
        if len(X_day) < 2 or len(Y_day) < 2:
            hist_parts.append(Xm.where(mX, 0.0).rename("rsds").to_frame())
            fut_parts.append(Zp.where(mZ, 0.0).rename("rsds").to_frame())
            continue

        # Run external QDM on daylight-only sequences
        hist_bc_day, fut_bc_day = _run_qdm_external(X_day, Z_day, Y_day, ratio=use_ratio)

        # Recompose: nights=0, days=corrected
        # Future
        fut_out = pd.Series(0.0, index=Zp.index, name="rsds")
        if not Z_day.empty and not fut_bc_day.empty:
            fut_out.loc[Z_day.index] = fut_bc_day.values
        fut_out = fut_out.clip(lower=0.0)
        fut_parts.append(fut_out.to_frame())

        # Historical
        hist_out = pd.Series(0.0, index=Xm.index, name="rsds")
        if not hist_bc_day.empty:
            hist_out.loc[X_day.index] = hist_bc_day.values
        hist_out = hist_out.clip(lower=0.0)
        hist_parts.append(hist_out.to_frame())

    rsds_hist = (pd.concat(hist_parts).sort_index() if hist_parts else pd.DataFrame(columns=["rsds"]))
    rsds_fut  = (pd.concat(fut_parts ).sort_index() if fut_parts  else pd.DataFrame(columns=["rsds"]))
    rsds_hist.index.name = df_rsds_hist.index.name or "timestamp"
    rsds_fut .index.name = df_rsds_future.index.name or "timestamp"
    return rsds_hist, rsds_fut

def _qdm_scalar_monthly(
    df_hist: pd.DataFrame, df_future: pd.DataFrame, df_obs: pd.DataFrame, *, name: str, use_ratio: bool
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generic monthly QDM wrapper for a single variable. Why: avoid duplication."""
    h = _to_one_series(df_hist, name)
    f = _to_one_series(df_future, name)
    o = _to_one_series(df_obs, name)

    hist_parts, fut_parts = [], []
    for m in range(1, 13):
        Xm = h[h.index.month == m]
        Yo = o[o.index.month == m]
        Zp = f[f.index.month == m]
        if Xm.empty and Zp.empty:
            continue
        # Intersect calibration times
        idx = Xm.index.intersection(Yo.index)
        X = Xm.loc[idx]
        Y = Yo.loc[idx]
        if len(X) < 2 or len(Y) < 2:
            if not Xm.empty: hist_parts.append(Xm.rename(name).to_frame())
            if not Zp.empty: fut_parts.append(Zp.rename(name).to_frame())
            continue

        X_bc, Z_bc = _run_qdm_external(X, Zp, Y, ratio=use_ratio)
        hist_parts.append(pd.Series(X_bc.values, index=X.index, name=name).to_frame())
        if not Zp.empty:
            fut_parts.append(pd.Series(Z_bc.values, index=Zp.index, name=name).to_frame())

    hist = pd.concat(hist_parts).sort_index() if hist_parts else pd.DataFrame(columns=[name])
    fut  = pd.concat(fut_parts ).sort_index() if fut_parts  else pd.DataFrame(columns=[name])

    # Physical bounds
    if name in ("pr", "rsds"):
        hist[name] = hist[name].clip(lower=0.0)
        fut[name]  = fut[name].clip(lower=0.0)

    hist.index.name = df_hist.index.name or "timestamp"
    fut.index.name  = df_future.index.name or "timestamp"
    return hist, fut

def qdm_pr_external_monthly(
    df_pr_hist: pd.DataFrame, df_pr_future: pd.DataFrame, df_pr_obr: pd.DataFrame, *, use_ratio: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly QDM for precipitation; returns (hist_bc, future_bc)."""
    return _qdm_scalar_monthly(df_pr_hist, df_pr_future, df_pr_obr, name="pr", use_ratio=use_ratio)

def qdm_uas_external_monthly(
    df_uas_hist: pd.DataFrame, df_uas_future: pd.DataFrame, df_uas_obr: pd.DataFrame, *, use_ratio: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly QDM for U-wind (signed). Prefer additive (use_ratio=False)."""
    return _qdm_scalar_monthly(df_uas_hist, df_uas_future, df_uas_obr, name="uas", use_ratio=use_ratio)

def qdm_vas_external_monthly(
    df_vas_hist: pd.DataFrame, df_vas_future: pd.DataFrame, df_vas_obr: pd.DataFrame, *, use_ratio: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly QDM for V-wind (signed). Prefer additive (use_ratio=False)."""
    return _qdm_scalar_monthly(df_vas_hist, df_vas_future, df_vas_obr, name="vas", use_ratio=use_ratio)




def _prepare_bias_corrected_frames(df_temp_hist, df_temp_future, df_temp_obr,
                                    df_rh_hist, df_rh_future, df_rh_obr,
                                    df_ps_hist, df_ps_future, df_ps_obr,
                                    df_sfcWind_hist, df_sfcWind_future, df_sfcWind_obr,
                                    df_uas_hist, df_uas_future, df_uas_obr,
                                    df_vas_hist, df_vas_future, df_vas_obr,
                                    df_rsds_hist, df_rsds_future, df_rsds_obr,
                                    df_pr_hist, df_pr_future, df_pr_obr) -> Dict[str, pd.DataFrame]:

    results = run_mbcn_for_all_variables(
        df_temp_hist=df_temp_hist,
        df_temp_future=df_temp_future,
        df_temp_obr=df_temp_obr,
        df_rh_hist=df_rh_hist,
        df_rh_future=df_rh_future,
        df_rh_obr=df_rh_obr,
        df_ps_hist=df_ps_hist,
        df_ps_future=df_ps_future,
        df_ps_obr=df_ps_obr,
        df_sfcWind_hist=df_sfcWind_hist,
        df_sfcWind_future=df_sfcWind_future,
        df_sfcWind_obr=df_sfcWind_obr,
        iter_max=30,
    )

    df_temp_future_bc    = results["df_temp_future_bc"]
    df_rh_future_bc      = results["df_rh_future_bc"]
    df_ps_future_bc      = results["df_ps_future_bc"]
    df_sfcWind_future_bc = results["df_sfcWind_future_bc"]

    # Also expose historical bias-corrected outputs
    df_temp_hist_bc    = results["df_temp_hist_bc"]
    df_rh_hist_bc      = results["df_rh_hist_bc"]
    df_ps_hist_bc      = results["df_ps_hist_bc"]
    df_sfcWind_hist_bc = results["df_sfcWind_hist_bc"]

    df_temp_future_bc["tas"]       = df_temp_future_bc["tas"].round(1)
    df_rh_future_bc["hurs"]        = df_rh_future_bc["hurs"].round(0)
    df_ps_future_bc["ps"]          = df_ps_future_bc["ps"].round(0)
    df_sfcWind_future_bc["sfcWind"]= df_sfcWind_future_bc["sfcWind"].round(1)

    df_temp_hist_bc["tas"]         = df_temp_hist_bc["tas"].round(1)
    df_rh_hist_bc["hurs"]          = df_rh_hist_bc["hurs"].round(0)
    df_ps_hist_bc["ps"]            = df_ps_hist_bc["ps"].round(0)
    df_sfcWind_hist_bc["sfcWind"]  = df_sfcWind_hist_bc["sfcWind"].round(1)


    from metpy.units import units
    import metpy.calc as mpcalc


    df_td_future_bc = pd.DataFrame(
        {
            "td": mpcalc.dewpoint_from_relative_humidity(
                df_temp_future_bc["tas"].to_numpy() * units.degC,
                df_rh_future_bc["hurs"].to_numpy() * units.percent  # RH already 1..100
            ).to("degC").m
        },
        index=df_temp_future_bc.index,
    ).round(1)

    print("Datafrmaes for tas, td, hurs, ps, sfcWind are ready.")

    # Save to CSV in same directory as script
    #temp_bc_path = os.path.join(SCENARIO_DIR, "temperature_bc_2025_2084.csv")
    #df_temp_future_bc.to_csv(temp_bc_path)

    #td_bc_path = os.path.join(SCENARIO_DIR, "dewtemperature_bc_2025_2084.csv")
    #df_td_future_bc.to_csv(td_bc_path)

    #rh_bc_path = os.path.join(SCENARIO_DIR, "relhumidity_bc_2025_2084.csv")
    #df_rh_future_bc.to_csv(rh_bc_path)

    #ps_bc_path = os.path.join(SCENARIO_DIR, "pressure_bc_2006_2024.csv")
    #df_ps_hist_bc.to_csv(ps_bc_path)

    #sfcWind_bc_path = os.path.join(SCENARIO_DIR, "windspeed_bc_2006_2024.csv")
    #df_sfcWind_hist_bc.to_csv(sfcWind_bc_path)

    df_rsds_hist_bc, df_rsds_future_bc = qdm_rsds_external_monthly(df_rsds_hist, df_rsds_future, df_rsds_obr, lat=51.906, lon=4.386, use_ratio=False, elev_thresh_deg=0.0)

    df_rsds_hist_bc["rsds"]   = df_rsds_hist_bc["rsds"].round(0)
    df_rsds_future_bc["rsds"] = df_rsds_future_bc["rsds"].round(0)

    print("Dataframe for rsds/GHI is ready.")

    #rsds_bc_path = os.path.join(SCENARIO_DIR, "rsds_bc_2025_2084.csv")
    #df_rsds_future_bc.to_csv(rsds_bc_path)


    LAT, LON = 51.906, 4.38

    times = df_rsds_future_bc.index
    times = times.tz_localize("UTC") if times.tz is None else times.tz_convert("UTC")

    sp    = pvlib.solarposition.get_solarposition(times, LAT, LON, method="nrel_numpy")
    zen   = sp["apparent_zenith"]
    elev  = sp["apparent_elevation"]
    ghi   = pd.to_numeric(df_rsds_future_bc["rsds"], errors="coerce").astype(float)  # W/m^2

    # --- ERBS decomposition ---
    erbs   = pvlib.irradiance.erbs(ghi=ghi, zenith=zen, datetime_or_doy=times)
    dni    = erbs["dni"].clip(lower=0)
    dhi    = erbs["dhi"].clip(lower=0)

    # Night clamp
    dni = dni.where(elev > 0, 0.0)
    dhi = dhi.where(elev > 0, 0.0)

    # (Optional) enforce energy closure after masking
    cosz = np.cos(np.radians(zen))
    dhi  = (ghi - dni * cosz).clip(lower=0)

    # make step length a Series aligned to your index
    dt_hours = pd.Series(times).diff().dt.total_seconds().div(3600).fillna(1.0)
    dt_hours.index = times  # align by timestamp

    # keep everything as pandas Series; then you can use 'Int64'
    dni_whm2 = (dni * dt_hours).round(0).astype("Int64")
    dhi_whm2 = (dhi * dt_hours).round(0).astype("Int64")

    df_epw_rad_future = pd.DataFrame({"DNI": dni_whm2, "DHI": dhi_whm2}, index=times)

    #rad_bc_path = os.path.join(SCENARIO_DIR, "rad_bc_2025_2084.csv")
    #df_epw_rad_future.to_csv(rad_bc_path)

    print("Dataframes for DNI and DHI are ready.")

    df_pr_hist_bc, df_pr_future_bc = qdm_pr_external_monthly(df_pr_hist, df_pr_future, df_pr_obr, use_ratio=False)

    df_pr_hist_bc["pr"]   = df_pr_hist_bc["pr"].round(0)
    df_pr_future_bc["pr"] = df_pr_future_bc["pr"].round(0)

    #pr_bc_path = os.path.join(SCENARIO_DIR, "pr_bc_2025_2084.csv")
    #df_pr_future_bc.to_csv(pr_bc_path)

    print("Dataframe for pr is ready.")

    df_uas_hist_bc, df_uas_future_bc = qdm_uas_external_monthly(df_uas_hist, df_uas_future, df_uas_obr, use_ratio=False)

    df_uas_hist_bc["uas"] = df_uas_hist_bc["uas"].round(3)
    df_uas_future_bc["uas"] = df_uas_future_bc["uas"].round(3)

    #uas_bc_path = os.path.join(SCENARIO_DIR, "uas_bc_2025_2084.csv")
    #df_uas_future_bc.to_csv(uas_bc_path)

    print("Dataframe for uas is ready.")

    df_vas_hist_bc, df_vas_future_bc = qdm_vas_external_monthly(df_vas_hist, df_vas_future, df_vas_obr, use_ratio=False)

    df_vas_hist_bc["vas"] = df_vas_hist_bc["vas"].round(3)
    df_vas_future_bc["vas"] = df_vas_future_bc["vas"].round(3)

    #uas_bc_path = os.path.join(SCENARIO_DIR, "uas_bc_2025_2084.csv")
    #df_vas_future_bc.to_csv(uas_bc_path)

    print("Dataframe for vas is ready.")

    CALM_THRESH = 0.5  # m/s; EPW calm threshold

    idx = df_uas_future_bc.index.intersection(df_vas_future_bc.index)

    u = df_uas_future_bc.loc[idx, "uas"].to_numpy(dtype=float) * units("m/s")
    v = df_vas_future_bc.loc[idx, "vas"].to_numpy(dtype=float) * units("m/s")

    ws = mpcalc.wind_speed(u, v).to("m/s").m
    wd = mpcalc.wind_direction(u, v).to("degree").m  # 0=N, 90=E, 180=S, 270=W

    wd = np.where(np.isnan(ws), np.nan, np.where(ws < CALM_THRESH, 0.0, wd))

    wd = (np.rint(np.mod(wd, 360.0)) % 360)

    df_wind_dir_future_bc = pd.DataFrame({"WindDir": wd}, index=idx)
    df_wind_dir_future_bc["WindDir"] = df_wind_dir_future_bc["WindDir"].astype("Int64")

    #wind_dir_bc_path = os.path.join(SCENARIO_DIR, "wind_dir_bc_2025_2084.csv")
    #df_wind_dir_future_bc.to_csv(wind_dir_bc_path)

    print("Dataframe for wind direction is ready.")
    print("Bias Correction Complete.")

    return {
        # rounded MBCn outputs
        "df_temp_hist_bc": df_temp_hist_bc,
        "df_temp_future_bc": df_temp_future_bc,
        "df_rh_hist_bc": df_rh_hist_bc,
        "df_rh_future_bc": df_rh_future_bc,
        "df_ps_hist_bc": df_ps_hist_bc,
        "df_ps_future_bc": df_ps_future_bc,
        "df_sfcWind_hist_bc": df_sfcWind_hist_bc,
        "df_sfcWind_future_bc": df_sfcWind_future_bc,
        # derived
        "df_td_future_bc": df_td_future_bc,
        "df_rsds_hist_bc": df_rsds_hist_bc,
        "df_rsds_future_bc": df_rsds_future_bc,
        "df_epw_rad_future": df_epw_rad_future,
        "df_pr_hist_bc": df_pr_hist_bc,
        "df_pr_future_bc": df_pr_future_bc,
        "df_uas_hist_bc": df_uas_hist_bc,
        "df_uas_future_bc": df_uas_future_bc,
        "df_vas_hist_bc": df_vas_hist_bc,
        "df_vas_future_bc": df_vas_future_bc,
        "df_wind_dir_future_bc": df_wind_dir_future_bc,
    }


# EPW export (2025–2084) — Rotterdam metadata + fixed pr_qty = 1 hr

# Ladybug-based EPW export (2025–2084) for Rotterdam

# Ladybug

# ---- Output ----


# ---- Inputs expected in globals (tz-aware UTC, hourly) ----
# df_temp_future_bc["tas"]                °C
# df_td_future_bc["td"]                  °C (dew point)
# df_rh_future_bc["hurs"]                %
# df_ps_future_bc["ps"]                  Pa
# df_rsds_future_bc["rsds"]              Wh/m²
# df_epw_rad_future[["DNI","DHI"]]      Wh/m²
# df_sfcWind_future_bc["sfcWind"]        m/s
# df_wind_dir_future_bc["WindDir"]       degrees
# df_pr_future_bc["pr"]                  mm


def _local_year_index(y: int) -> pd.DatetimeIndex:
    # 00:00 on Jan 1 through 23:00 on Dec 31; keep Feb 29 when present
    return pd.date_range(f"{y}-01-01 00:00", f"{y}-12-31 23:00", freq="1h")



def _to_local_values(s: pd.Series, y: int, tz_hours: float, ndigits: int | None) -> list[float]:
    s = pd.to_numeric(getattr(s, "squeeze", lambda: s)(), errors="coerce")
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError("Series must have a DatetimeIndex.")
    # Treat input as UTC (already tz-aware UTC in your pipeline)
    idx_utc = s.index if s.index.tz is not None else s.index.tz_localize("UTC")
    # Shift to fixed local standard time (no DST per EPW)
    s_loc = s.set_axis(idx_utc).tz_convert("UTC").shift(freq=pd.Timedelta(hours=tz_hours)).tz_localize(None)
    # Align to the exact local-year index; fill boundaries to avoid NaN at edges
    loc_idx = _local_year_index(y)
    s_loc = s_loc.reindex(loc_idx)
    s_loc = s_loc.bfill().ffill()
    if ndigits is not None:
        s_loc = s_loc.round(ndigits)
    return s_loc.astype(float).tolist()



def _fill(values: float | int, n: int) -> list:
    return [values] * n


def _set_optional_missing(epw: EPW, n: int) -> None:
    # EPW spec missing sentinels for optional fields
    epw.total_sky_cover.values = _fill(99, n)                 # tenths, missing=99
    epw.opaque_sky_cover.values = _fill(99, n)                # tenths, missing=99
    epw.horizontal_infrared_radiation_intensity.values = _fill(9999, n)   # Wh/m²
    epw.global_horizontal_illuminance.values = _fill(999999, n)           # lux
    epw.direct_normal_illuminance.values = _fill(999999, n)               # lux
    epw.diffuse_horizontal_illuminance.values = _fill(999999, n)          # lux
    epw.zenith_luminance.values = _fill(9999, n)                          # Cd/m² (tens)
    epw.visibility.values = _fill(9999, n)                                 # km
    epw.ceiling_height.values = _fill(99999, n)                            # m
    epw.present_weather_observation.values = _fill(9, n)                   # 9 = missing
    epw.present_weather_codes.values = _fill("999999999", n)               # 9-digit code text
    epw.precipitable_water.values = _fill(999, n)                           # mm
    epw.aerosol_optical_depth.values = _fill(0.999, n)                      # thousandths
    epw.snow_depth.values = _fill(999, n)                                    # cm
    epw.days_since_last_snowfall.values = _fill(99, n)                       # days
    # albedo optional – leave unset


def _assert_no_nan(lst: list[float], name: str, year: int) -> None:
    arr = np.asarray(lst, dtype=float)
    if np.isnan(arr).any():
        idxs = np.where(np.isnan(arr))[0][:5]
        raise ValueError(f"NaN found in {name} for {year} at positions {idxs.tolist()}")


def write_epw_years_2025_2084_ladybug(_d: Dict[str, pd.DataFrame]) -> None:

    CITY, STATE, COUNTRY = "Rotterdam", "South Holland", "Netherlands"
    LAT, LON, TZ, ELEV   = 51.9056, 4.3856, 1.0, 2.0
    FILE_PREFIX          = "Rotterdam"
    if SCENARIO_INPUT == "8.5":
        FILE_NAME_PART = "RCP85"
    elif SCENARIO_INPUT == "4.5":
        FILE_NAME_PART = "RCP45"
    else:
        FILE_NAME_PART = "RCP26"

    # Aliases for readability
    df_temp_future_bc    = _d["df_temp_future_bc"]
    df_td_future_bc      = _d["df_td_future_bc"]
    df_rh_future_bc      = _d["df_rh_future_bc"]
    df_ps_future_bc      = _d["df_ps_future_bc"]
    df_rsds_future_bc    = _d["df_rsds_future_bc"]
    df_epw_rad_future    = _d["df_epw_rad_future"]
    df_sfcWind_future_bc = _d["df_sfcWind_future_bc"]
    df_wind_dir_future_bc= _d["df_wind_dir_future_bc"]
    df_pr_future_bc      = _d["df_pr_future_bc"]

    for y in tqdm(range(2025, 2085), desc="Writing EPW (Ladybug)", unit="year"):
        epw = EPW.from_missing_values(
            is_leap_year=((y % 4 == 0) and (y % 100 != 0)) or (y % 400 == 0)
        )
        epw.location = Location(CITY, STATE, COUNTRY, LAT, LON, TZ, ELEV)

        loc_idx = _local_year_index(y)
        n = len(loc_idx)
        epw.years.values = [y] * n

        # Helper
        def L(series, round_ndigits: int) -> list:
            return _to_local_values(series, y, TZ, round_ndigits)

        drybulb = L(df_temp_future_bc["tas"],         1)
        dewpt   = L(df_td_future_bc["td"],            1)
        rh      = L(df_rh_future_bc["hurs"],          0)
        press   = L(df_ps_future_bc["ps"],            0)
        ghi     = L(df_rsds_future_bc["rsds"],        0)
        dni     = L(df_epw_rad_future["DNI"],         0)
        dhi     = L(df_epw_rad_future["DHI"],         0)
        wspd    = L(df_sfcWind_future_bc["sfcWind"],  1)
        wdir    = L(_d["df_wind_dir_future_bc"]["WindDir"], 0)
        lpd     = L(df_pr_future_bc["pr"],            0)  # mm
        lpq     = _fill(1, n)  # hr

        for name, lst in (
            ("DryBulb", drybulb), ("DewPoint", dewpt), ("RelHum", rh),
            ("AtmPress", press), ("GHI", ghi), ("DNI", dni), ("DHI", dhi),
            ("WindSpd", wspd), ("WindDir", wdir), ("LiqPrecDepth", lpd), ("LiqPrecQty", lpq),
        ):
            _assert_no_nan(lst, name, y)

        epw.dry_bulb_temperature.values         = drybulb
        epw.dew_point_temperature.values        = dewpt
        epw.relative_humidity.values            = rh
        epw.atmospheric_station_pressure.values = press
        epw.global_horizontal_radiation.values  = ghi
        epw.direct_normal_radiation.values      = dni
        epw.diffuse_horizontal_radiation.values = dhi
        epw.wind_speed.values                   = wspd
        epw.wind_direction.values               = wdir
        epw.liquid_precipitation_depth.values   = lpd
        epw.liquid_precipitation_quantity.values= lpq

        _set_optional_missing(epw, n)

        out_path = EPW_OUT_DIR / f"{FILE_PREFIX}_{FILE_NAME_PART}_{y}.epw"
        epw.write(str(out_path))



def run_weather_model() -> dict[str, str]:
    """
    Orchestrates: download inputs from S3, compute, write EPWs, upload EPWs to S3.
    """
    preflight()
    # 1) NetCDF inputs
    dirs = prepare_input_directories()
    global INPUT_DIR_temp, INPUT_DIR_rh, INPUT_DIR_ps, INPUT_DIR_sfcWind
    global INPUT_DIR_uas, INPUT_DIR_vas, INPUT_DIR_rsds, INPUT_DIR_pr
    global EPW_OUT_DIR

    INPUT_DIR_temp    = dirs["temp"]
    INPUT_DIR_rh      = dirs["rh"]
    INPUT_DIR_ps      = dirs["ps"]
    INPUT_DIR_sfcWind = dirs["sfcWind"]
    INPUT_DIR_uas     = dirs["uas"]
    INPUT_DIR_vas     = dirs["vas"]
    INPUT_DIR_rsds    = dirs["rsds"]
    INPUT_DIR_pr      = dirs["pr"]

    # 2) Observations
    df_temp_obr, df_rh_obr, df_ps_obr, df_pr_obr, df_rsds_obr, df_sfcWind_obr, df_uas_obr, df_vas_obr = load_observed_panels_from_s3()

    # 3) Output dir
    from pathlib import Path
    import tempfile
    global EPW_OUT_DIR
    EPW_OUT_DIR = Path(tempfile.mkdtemp(prefix="epw_out_"))

    # 4) Process & write EPWs
    df_temp_hist, df_temp_future = _prepare_raw_frames_temp()
    df_rh_hist, df_rh_future = _prepare_raw_frames_rh()
    df_ps_hist, df_ps_future = _prepare_raw_frames_ps()
    df_sfcWind_hist, df_sfcWind_future = _prepare_raw_frames_sfcWind()
    df_uas_hist, df_uas_future = _prepare_raw_frames_uas()
    df_vas_hist, df_vas_future = _prepare_raw_frames_vas()
    df_rsds_hist, df_rsds_future = _prepare_raw_frames_rsds()
    df_pr_hist, df_pr_future = _prepare_raw_frames_pr()



    # your existing raw builders
    derived = _prepare_bias_corrected_frames(df_temp_hist, df_temp_future, df_temp_obr,
                                    df_rh_hist, df_rh_future, df_rh_obr,
                                    df_ps_hist, df_ps_future, df_ps_obr,
                                    df_sfcWind_hist, df_sfcWind_future, df_sfcWind_obr,
                                    df_uas_hist, df_uas_future, df_uas_obr,
                                    df_vas_hist, df_vas_future, df_vas_obr,
                                    df_rsds_hist, df_rsds_future, df_rsds_obr,
                                    df_pr_hist, df_pr_future, df_pr_obr)     # now includes postprocess


    write_epw_years_2025_2084_ladybug(derived)

    # 5) Upload EPWs to S3
    _upload_dir(S3_BUCKET, S3_OUTPUT_PREFIX, str(EPW_OUT_DIR))

    result = {
        "scenario": SCENARIO_INPUT,
        "epw_prefix": f"s3://{S3_BUCKET}/{S3_OUTPUT_PREFIX.strip('/')}",
    }
    print(json.dumps(result))
    return result

if __name__ == "__main__":
    run_weather_model()



