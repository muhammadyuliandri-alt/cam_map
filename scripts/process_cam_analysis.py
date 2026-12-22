import os
import json
import time
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import xarray as xr
from numba import njit, prange
from PIL import Image
from ecmwf.opendata import Client

# ================= KONFIGURASI =================
OUT_DIR = "web_analysis/data"

# Samakan domain & level dengan scripts/process_cam.py
LAT_MIN, LAT_MAX = -15.0, 60.0
LON_MIN, LON_MAX = 70.0, 160.0
PT_LEVELS = np.array([280.0, 290.0, 298.0, 300.0, 310.0], dtype=np.float32)
P_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250]

# Maksimalkan hingga 4 hari ke belakang (16 titik waktu per 6 jam).
# Siklus yang sudah terhapus (404) di AWS/Google akan otomatis di-[skip].
DAYS_BACK = 4
INTERVAL_HOURS = 6

# Skala warna sama dengan CAM prakiraan
CAM_VMIN, CAM_VMAX = 0.0, 400.0
COLOR_BINS = 64

# Utamakan cloud mirror agar cepat & hindari 503 di portal utama ecmwf
SOURCES = ["aws", "google"]
MAX_WORKERS = 2

YLGNBU_STOPS = np.array([
    [255, 255, 217], [237, 248, 177], [199, 233, 180],
    [127, 205, 187], [65,  182, 196], [29,  145, 192],
    [34,  94,  168], [37,  52,  148], [8,   29,  88],
], dtype=np.float32)


# ================= RUMUS CAM PARALEL =================
@njit(parallel=True)
def compute_cam_dp(p_ref, p_fac, pt_ref, ps, ts, t):
    rdvcp = np.float32(287.0 / 1004.5)
    p0 = np.float32(1000.0)
    nz, ny, nx = t.shape
    nz_pt = pt_ref.shape[0]
    dp_pt = np.zeros((nz_pt, ny, nx), dtype=np.float32)

    for j in prange(ny):
        pt_col = np.empty(nz, dtype=np.float32)
        ptwk = np.empty(nz + 1, dtype=np.float32)
        for i in range(nx):
            ps_ij = ps[j, i]
            ts_ij = ts[j, i]
            if not np.isfinite(ps_ij) or ps_ij <= 0.0 or not np.isfinite(ts_ij):
                continue
            pts_ij = ts_ij * (p0 / ps_ij) ** rdvcp
            for k in range(nz):
                pt_col[k] = t[k, j, i] * p_fac[k]

            ks = 0
            rev = 0
            for k in range(nz):
                if p_ref[k] < ps_ij:
                    ptmin = pts_ij
                    ks = k
                    rev = ks
                    for kk in range(k, nz):
                        if pt_col[kk] <= ptmin:
                            ptmin = pt_col[kk]
                            rev = k + 1
                    break

            if rev != ks:
                idx_rev = rev - 1
                pts_ij = pt_col[idx_rev] - np.float32(0.01)
                if rev >= 2:
                    for k in range(idx_rev - 1, -1, -1):
                        pt_col[k] = pt_col[k + 1] - np.float32(0.01)
                    pts_ij = pt_col[0] - np.float32(0.01)

            for k in range(nz):
                ptwk[k + 1] = pt_col[k]
            for k in range(0, ks + 1):
                ptwk[k] = pts_ij

            for m in range(nz_pt):
                target_pt = pt_ref[m]
                if ptwk[ks] <= target_pt:
                    p_pt = ps_ij
                    for kk in range(ks, nz):
                        a = (ptwk[kk] - target_pt) * (ptwk[kk + 1] - target_pt)
                        if a <= 0.0:
                            denom = ptwk[kk + 1] - ptwk[kk]
                            if denom == 0.0:
                                w1 = np.float32(0.5)
                                w2 = np.float32(0.5)
                            else:
                                w1 = (ptwk[kk + 1] - target_pt) / denom
                                w2 = (target_pt - ptwk[kk]) / denom
                            p1 = ps_ij if kk == 0 else (ps_ij if ps_ij <= p_ref[kk - 1] else p_ref[kk - 1])
                            p2 = p_ref[kk]
                            p_pt = w1 * p1 + w2 * p2
                            break
                    dp = ps_ij - p_pt
                    dp_pt[m, j, i] = dp if dp >= 0.0 else np.float32(0.0)
    return dp_pt


# ================= REPROYEKSI CEPAT & PNG 8-BIT =================
def build_palette(stops, n_bins=COLOR_BINS):
    pal = np.zeros((256, 3), dtype=np.uint8)
    x_stops = np.linspace(0.0, 1.0, len(stops))
    x_out = np.linspace(0.0, 1.0, n_bins)
    for c in range(3):
        pal[1 : 1 + n_bins, c] = np.rint(np.interp(x_out, x_stops, stops[:, c])).astype(np.uint8)
    return pal.flatten().tolist()


def build_mercator_lut(lats, lons):
    flip_y = bool(lats[0] > lats[-1])
    lats_asc = lats[::-1].astype(np.float64) if flip_y else lats.astype(np.float64)
    lat_min_a, lat_max_a = float(lats_asc[0]), float(lats_asc[-1])
    lon_min_a, lon_max_a = float(min(lons[0], lons[-1])), float(max(lons[0], lons[-1]))
    merc_bot = np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_min_a) / 2.0))
    merc_top = np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_max_a) / 2.0))
    out_h = max(1, int(round(len(lons) * (merc_top - merc_bot) / np.deg2rad(lon_max_a - lon_min_a))))
    merc_targets = np.linspace(merc_top, merc_bot, out_h)
    lat_targets = np.rad2deg(2.0 * np.arctan(np.exp(merc_targets)) - np.pi / 2.0)
    pos = np.interp(lat_targets, lats_asc, np.arange(len(lats_asc), dtype=np.float64))
    i0 = np.clip(np.floor(pos).astype(np.int32), 0, len(lats_asc) - 2)
    i1 = i0 + 1
    w1 = (pos - i0).astype(np.float32)
    w0 = (1.0 - w1).astype(np.float32)
    return flip_y, i0, i1, w0, w1, [[lat_min_a, lon_min_a], [lat_max_a, lon_max_a]]


def save_palette_png(data_2d, lut, palette, out_path, vmin=CAM_VMIN, vmax=CAM_VMAX, n_bins=COLOR_BINS):
    flip_y, i0, i1, w0, w1, _ = lut
    arr_asc = data_2d[::-1, :] if flip_y else data_2d
    merc = w0[:, None] * arr_asc[i0, :] + w1[:, None] * arr_asc[i1, :]
    idx = np.zeros(merc.shape, dtype=np.uint8)
    threshold = vmin + 1.0
    mask = np.isfinite(merc) & (merc > threshold)
    if np.any(mask):
        norm = np.clip((merc[mask] - threshold) / (vmax - threshold), 0.0, 1.0)
        idx[mask] = np.rint(norm * (n_bins - 1)).astype(np.uint8) + 1
    img = Image.fromarray(idx, mode="P")
    img.putpalette(palette)
    img.save(out_path, format="PNG", transparency=0, optimize=True)


# ================= UNDUH ANALISIS (STEP 0) 3 HARI TERAKHIR =================
def find_latest_analysis_time():
    for src in SOURCES:
        try:
            client = Client(
                source=src,
                resol="0p25",
                maximum_retries=1,
                retry_after=(2, 5, 2),
            )
            run_dt = client.latest(
                stream="oper", type="fc", step=0, param="t", levtype="pl", levelist=P_LEVELS
            )
            if run_dt.tzinfo is not None:
                run_dt = run_dt.replace(tzinfo=None)
            print(f"Mirror '{src}' | Analisis terbaru: {run_dt:%Y-%m-%d %H:%M UTC}", flush=True)
            return src, run_dt
        except Exception as exc:
            print(f"Mirror '{src}' gagal cek latest(): {exc}", flush=True)
    raise RuntimeError("Semua mirror cloud ECMWF gagal dihubungi.")


def download_analysis(dt, primary_source):
    tag = dt.strftime("%Y%m%d_%H")
    pl_file = f"an_pl_{tag}.grib2"
    sfc_file = f"an_sfc_{tag}.grib2"
    sources_try = [primary_source] + [s for s in SOURCES if s != primary_source]

    # Jam 00 & 12 memakai stream="oper", jam 06 & 18 memakai stream="scda"
    stream = "oper" if dt.hour in (0, 12) else "scda"
    run_date = dt.strftime("%Y%m%d")

    for src in sources_try:
        try:
            client = Client(
                source=src,
                resol="0p25",
                maximum_retries=1,
                retry_after=(2, 5, 2),
            )
            client.retrieve(
                date=run_date, time=dt.hour, stream=stream, type="fc", step=0,
                param="t", levtype="pl", levelist=P_LEVELS, target=pl_file,
            )
            client.retrieve(
                date=run_date, time=dt.hour, stream=stream, type="fc", step=0,
                param=["2t", "sp"], levtype="sfc", target=sfc_file,
            )
            return dt, tag, pl_file, sfc_file
        except Exception as exc:
            for f in (pl_file, sfc_file):
                if os.path.exists(f):
                    os.remove(f)
            print(f"  [retry] analisis {tag} ({stream}) di '{src}' gagal: {exc}", flush=True)
            time.sleep(1)

    print(f"  [skip] analisis {tag} tidak tersedia di semua mirror.", flush=True)
    return dt, tag, None, None


def read_arrays(pl_file, sfc_file):
    ds_pl = xr.open_dataset(pl_file, engine="cfgrib", backend_kwargs={"indexpath": ""})
    ds_t2m = xr.open_dataset(
        sfc_file, engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": "2t"}},
    )
    ds_sp = xr.open_dataset(
        sfc_file, engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": "sp"}},
    )
    try:
        ds_pl = ds_pl.sortby(["latitude", "longitude"]).sel(
            latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX)
        )
        ds_t2m = ds_t2m.sortby(["latitude", "longitude"]).sel(
            latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX)
        )
        ds_sp = ds_sp.sortby(["latitude", "longitude"]).sel(
            latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX)
        )
        ds_pl = ds_pl.sortby("isobaricInhPa", ascending=False)

        t_arr = np.ascontiguousarray(
            ds_pl["t"].transpose("isobaricInhPa", "latitude", "longitude").values, dtype=np.float32
        )
        t2m_key = "t2m" if "t2m" in ds_t2m else "2t"
        ts_arr = np.ascontiguousarray(
            ds_t2m[t2m_key].transpose("latitude", "longitude").values, dtype=np.float32
        )
        ps_arr = np.ascontiguousarray(
            ds_sp["sp"].transpose("latitude", "longitude").values / 100.0, dtype=np.float32
        )
        return (
            ds_pl["isobaricInhPa"].values.astype(np.float32),
            ds_pl["latitude"].values.astype(np.float32),
            ds_pl["longitude"].values.astype(np.float32),
            t_arr, ts_arr, ps_arr,
        )
    finally:
        ds_pl.close()
        ds_t2m.close()
        ds_sp.close()


def main():
    t0 = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    for old_file in os.listdir(OUT_DIR):
        if old_file.endswith(".png") or old_file == "analysis_manifest.json":
            os.remove(os.path.join(OUT_DIR, old_file))

    primary_src, latest_dt = find_latest_analysis_time()
    n_steps = int((DAYS_BACK * 24) / INTERVAL_HOURS)
    times = [latest_dt - timedelta(hours=INTERVAL_HOURS * i) for i in range(n_steps, 0, -1)]
    print(f"Mengunduh {len(times)} waktu analisis (3 hari ke belakang)...", flush=True)

    palette = build_palette(YLGNBU_STOPS, COLOR_BINS)
    p_fac_cache = None
    lut = None
    bounds = [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]]
    steps_map = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(download_analysis, dt, primary_src) for dt in times]
        for fut in as_completed(futures):
            dt, tag, pl_file, sfc_file = fut.result()
            if not pl_file or not sfc_file:
                continue
            try:
                p_ref, lats, lons, t_arr, ts_arr, ps_arr = read_arrays(pl_file, sfc_file)
            finally:
                for f in (pl_file, sfc_file):
                    if os.path.exists(f):
                        os.remove(f)

            if p_fac_cache is None:
                p_fac_cache = (np.float32(1000.0) / p_ref) ** np.float32(287.0 / 1004.5)
                lut = build_mercator_lut(lats, lons)
                bounds = lut[5]

            dp_pt = compute_cam_dp(p_ref, p_fac_cache, PT_LEVELS, ps_arr, ts_arr, t_arr)
            entry = {"time": f"{dt:%Y-%m-%d %H:%M UTC} (AN)"}
            for idx, pt in enumerate(PT_LEVELS):
                key = f"cam_{int(pt)}"
                png_name = f"an_{key}_{tag}.png"
                save_palette_png(dp_pt[idx], lut, palette, os.path.join(OUT_DIR, png_name))
                entry[key] = f"data/{png_name}"

            steps_map[dt] = entry
            print(f"  ✓ Analisis {dt:%Y-%m-%d %H:%M UTC} selesai", flush=True)

    manifest = {
        "updated_at": f"{latest_dt:%Y-%m-%d %H:%M UTC}",
        "bounds": bounds,
        "steps": [steps_map[dt] for dt in sorted(steps_map)],
    }
    with open(os.path.join(OUT_DIR, "analysis_manifest.json"), "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    print(f"Selesai dalam {time.perf_counter() - t0:.1f} detik | {len(steps_map)} waktu analisis.", flush=True)


if __name__ == "__main__":
    main()
