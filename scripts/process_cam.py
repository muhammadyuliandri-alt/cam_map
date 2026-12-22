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
OUT_DIR = "web/data"

# Domain peta: [lat_min, lat_max], [lon_min, lon_max]
LAT_MIN, LAT_MAX = -15.0, 60.0
LON_MIN, LON_MAX = 70.0, 160.0

# Level suhu potensial (K) untuk CAM & CAM Flux
PT_LEVELS = np.array([280.0, 290.0, 298.0, 300.0, 310.0], dtype=np.float32)

# Level tekanan untuk CAM & CAM Flux (urut turun)
P_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250]

# Jumlah step prakiraan (6 hari = 25 step)
# Untuk 15 hari penuh (61 step), ganti ke: list(range(0, 361, 6))
STEPS = list(range(0, 145, 6))

# Skala warna & kuantisasi PNG 8-bit
CAM_VMIN, CAM_VMAX, CAM_TICKS = 0.0, 400.0, [0, 100, 200, 300, 400]
COLOR_BINS = 64

# Pengaturan ekspor vektor CAM Flux JSON
FLUX_STRIDE = 8          # 8 * 0.25° = 2.0° (jarak antar panah)
FLUX_MIN_MAG = 50.0      # hPa * m/s (abaikan vektor sangat lemah)

# Urutan mirror ECMWF Open Data
SOURCES = ["google", "aws", "ecmwf"]
MAX_WORKERS = 3

# ColorBrewer YlGnBu 9-class (CAM)
YLGNBU_STOPS = np.array([
    [255, 255, 217],  # #FFFFD9
    [237, 248, 177],  # #EDF8B1
    [199, 233, 180],  # #C7E9B4
    [127, 205, 187],  # #7FCDBB
    [65,  182, 196],  # #41B6C4
    [29,  145, 192],  # #1D91C0
    [34,  94,  168],  # #225EA8
    [37,  52,  148],  # #253494
    [8,   29,  88],   # #081D58
], dtype=np.float32)


# ================= RUMUS CAM + CAM FLUX PARALEL (NUMBA) =================
@njit(parallel=True)
def compute_cam_and_flux(p_ref, p_fac, pt_ref, ps, ts, us, vs, t, u, v):
    """
    Output:
      dp_pt : (nz_pt, ny, nx) hPa
      uf_pt : (nz_pt, ny, nx) hPa * m/s
      vf_pt : (nz_pt, ny, nx) hPa * m/s
    """
    rdvcp = np.float32(287.0 / 1004.5)
    p0 = np.float32(1000.0)
    nz, ny, nx = t.shape
    nz_pt = pt_ref.shape[0]

    dp_pt = np.zeros((nz_pt, ny, nx), dtype=np.float32)
    uf_pt = np.zeros((nz_pt, ny, nx), dtype=np.float32)
    vf_pt = np.zeros((nz_pt, ny, nx), dtype=np.float32)

    for j in prange(ny):
        pt_col = np.empty(nz, dtype=np.float32)
        ptwk = np.empty(nz + 1, dtype=np.float32)
        u_wk = np.empty(nz + 1, dtype=np.float32)
        v_wk = np.empty(nz + 1, dtype=np.float32)
        p_wk = np.empty(nz + 1, dtype=np.float32)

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

            us_ij = us[j, i] if np.isfinite(us[j, i]) else np.float32(0.0)
            vs_ij = vs[j, i] if np.isfinite(vs[j, i]) else np.float32(0.0)

            for k in range(nz):
                ptwk[k + 1] = pt_col[k]
                u_wk[k + 1] = u[k, j, i] if np.isfinite(u[k, j, i]) else np.float32(0.0)
                v_wk[k + 1] = v[k, j, i] if np.isfinite(v[k, j, i]) else np.float32(0.0)
                p_wk[k + 1] = p_ref[k]

            for k in range(0, ks + 1):
                ptwk[k] = pts_ij
                u_wk[k] = us_ij
                v_wk[k] = vs_ij
                p_wk[k] = ps_ij

            for m in range(nz_pt):
                target_pt = pt_ref[m]
                if ptwk[ks] <= target_pt:
                    p_pt = ps_ij
                    uf_sum = np.float32(0.0)
                    vf_sum = np.float32(0.0)

                    for kk in range(ks, nz):
                        a = (ptwk[kk] - target_pt) * (ptwk[kk + 1] - target_pt)
                        p1 = ps_ij if kk == 0 else (ps_ij if ps_ij <= p_wk[kk] else p_wk[kk])
                        p2 = p_wk[kk + 1]

                        if a <= 0.0:
                            denom = ptwk[kk + 1] - ptwk[kk]
                            if denom == 0.0:
                                w1 = np.float32(0.5)
                                w2 = np.float32(0.5)
                            else:
                                w1 = (ptwk[kk + 1] - target_pt) / denom
                                w2 = (target_pt - ptwk[kk]) / denom

                            p_pt = w1 * p1 + w2 * p2
                            u_top = w1 * u_wk[kk] + w2 * u_wk[kk + 1]
                            v_top = w1 * v_wk[kk] + w2 * v_wk[kk + 1]
                            dp_seg = p1 - p_pt
                            if dp_seg > 0.0:
                                uf_sum += np.float32(0.5) * (u_wk[kk] + u_top) * dp_seg
                                vf_sum += np.float32(0.5) * (v_wk[kk] + v_top) * dp_seg
                            break
                        else:
                            dp_seg = p1 - p2
                            if dp_seg > 0.0:
                                uf_sum += np.float32(0.5) * (u_wk[kk] + u_wk[kk + 1]) * dp_seg
                                vf_sum += np.float32(0.5) * (v_wk[kk] + v_wk[kk + 1]) * dp_seg

                    dp = ps_ij - p_pt
                    if dp > 0.0:
                        dp_pt[m, j, i] = dp
                        uf_pt[m, j, i] = uf_sum
                        vf_pt[m, j, i] = vf_sum

    return dp_pt, uf_pt, vf_pt


# ================= REPROYEKSI CEPAT EPSG:3857 & PNG 8-BIT =================
def build_palette(stops, n_bins=COLOR_BINS):
    pal = np.zeros((256, 3), dtype=np.uint8)
    x_stops = np.linspace(0.0, 1.0, len(stops))
    x_out = np.linspace(0.0, 1.0, n_bins)
    for c in range(3):
        pal[1 : 1 + n_bins, c] = np.rint(
            np.interp(x_out, x_stops, stops[:, c])
        ).astype(np.uint8)
    return pal.flatten().tolist()


def build_mercator_lut(lats, lons):
    flip_y = bool(lats[0] > lats[-1])
    lats_asc = lats[::-1].astype(np.float64) if flip_y else lats.astype(np.float64)

    lat_min_actual = float(lats_asc[0])
    lat_max_actual = float(lats_asc[-1])
    lon_min_actual = float(min(lons[0], lons[-1]))
    lon_max_actual = float(max(lons[0], lons[-1]))

    merc_bot = np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_min_actual) / 2.0))
    merc_top = np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_max_actual) / 2.0))

    nx = len(lons)
    dlon_rad = np.deg2rad(lon_max_actual - lon_min_actual)
    out_h = max(1, int(round(nx * (merc_top - merc_bot) / dlon_rad)))

    merc_targets = np.linspace(merc_top, merc_bot, out_h)
    lat_targets = np.rad2deg(2.0 * np.arctan(np.exp(merc_targets)) - np.pi / 2.0)

    pos = np.interp(lat_targets, lats_asc, np.arange(len(lats_asc), dtype=np.float64))
    i0 = np.clip(np.floor(pos).astype(np.int32), 0, len(lats_asc) - 2)
    i1 = i0 + 1
    w1 = (pos - i0).astype(np.float32)
    w0 = (1.0 - w1).astype(np.float32)

    bounds = [[lat_min_actual, lon_min_actual], [lat_max_actual, lon_max_actual]]
    return flip_y, i0, i1, w0, w1, bounds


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


def save_flux_json(uf_2d, vf_2d, lats, lons, out_path, stride=FLUX_STRIDE, min_mag=FLUX_MIN_MAG):
    points = []
    ny, nx = uf_2d.shape
    for j in range(0, ny, stride):
        lat = round(float(lats[j]), 2)
        for i in range(0, nx, stride):
            u_val = float(uf_2d[j, i])
            v_val = float(vf_2d[j, i])
            if not (np.isfinite(u_val) and np.isfinite(v_val)):
                continue
            mag = (u_val * u_val + v_val * v_val) ** 0.5
            if mag < min_mag:
                continue
            points.append([
                lat,
                round(float(lons[i]), 2),
                round(u_val, 1),
                round(v_val, 1),
            ])
    with open(out_path, "w") as f:
        json.dump(points, f, separators=(",", ":"))


# ================= UNDUH PARALEL DENGAN FALLBACK MIRROR =================
def find_latest_run():
    for src in SOURCES:
        try:
            client = Client(source=src, resol="0p25")
            run_dt = client.latest(
                stream="oper",
                type="fc",
                step=max(STEPS),
                param="t",
                levtype="pl",
                levelist=P_LEVELS,
            )
            print(f"Menggunakan mirror '{src}', siklus IFS: {run_dt:%Y-%m-%d %H:%M UTC}", flush=True)
            return src, run_dt
        except Exception as exc:
            print(f"Mirror '{src}' gagal saat cek latest(): {exc}", flush=True)
    raise RuntimeError("Semua mirror ECMWF gagal dihubungi.")


def download_step(step, run_date, run_hour, primary_source):
    pl_file = f"ifs_pl_{step:03d}.grib2"
    sfc_file = f"ifs_sfc_{step:03d}.grib2"
    sources_try = [primary_source] + [s for s in SOURCES if s != primary_source]

    last_err = None
    for src in sources_try:
        try:
            client = Client(source=src, resol="0p25")
            client.retrieve(
                date=run_date, time=run_hour,
                stream="oper", type="fc", step=step,
                param=["t", "u", "v"], levtype="pl", levelist=P_LEVELS,
                target=pl_file,
            )
            client.retrieve(
                date=run_date, time=run_hour,
                stream="oper", type="fc", step=step,
                param=["2t", "sp", "10u", "10v"], levtype="sfc",
                target=sfc_file,
            )
            return step, pl_file, sfc_file
        except Exception as exc:
            last_err = exc
            for f in (pl_file, sfc_file):
                if os.path.exists(f):
                    os.remove(f)
            print(f"  [retry] step +{step:03d} di '{src}' gagal: {exc}", flush=True)
            time.sleep(2)

    raise RuntimeError(f"Gagal mengunduh step +{step:03d}: {last_err}")


def read_step_arrays(pl_file, sfc_file):
    ds_pl = xr.open_dataset(
        pl_file, engine="cfgrib", backend_kwargs={"indexpath": ""}
    )
    ds_t2m = xr.open_dataset(
        sfc_file, engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": "2t"}},
    )
    ds_sp = xr.open_dataset(
        sfc_file, engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": "sp"}},
    )
    ds_u10 = xr.open_dataset(
        sfc_file, engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": "10u"}},
    )
    ds_v10 = xr.open_dataset(
        sfc_file, engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": "10v"}},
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
        ds_u10 = ds_u10.sortby(["latitude", "longitude"]).sel(
            latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX)
        )
        ds_v10 = ds_v10.sortby(["latitude", "longitude"]).sel(
            latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX)
        )

        ds_pl = ds_pl.sortby("isobaricInhPa", ascending=False)

        t_arr = np.ascontiguousarray(
            ds_pl["t"].transpose("isobaricInhPa", "latitude", "longitude").values,
            dtype=np.float32,
        )
        u_arr = np.ascontiguousarray(
            ds_pl["u"].transpose("isobaricInhPa", "latitude", "longitude").values,
            dtype=np.float32,
        )
        v_arr = np.ascontiguousarray(
            ds_pl["v"].transpose("isobaricInhPa", "latitude", "longitude").values,
            dtype=np.float32,
        )

        t2m_key = "t2m" if "t2m" in ds_t2m else "2t"
        ts_arr = np.ascontiguousarray(
            ds_t2m[t2m_key].transpose("latitude", "longitude").values,
            dtype=np.float32,
        )
        ps_arr = np.ascontiguousarray(
            ds_sp["sp"].transpose("latitude", "longitude").values / 100.0,
            dtype=np.float32,
        )
        u10_key = "u10" if "u10" in ds_u10 else "10u"
        v10_key = "v10" if "v10" in ds_v10 else "10v"
        us_arr = np.ascontiguousarray(
            ds_u10[u10_key].transpose("latitude", "longitude").values,
            dtype=np.float32,
        )
        vs_arr = np.ascontiguousarray(
            ds_v10[v10_key].transpose("latitude", "longitude").values,
            dtype=np.float32,
        )

        p_ref = ds_pl["isobaricInhPa"].values.astype(np.float32)
        lats = ds_pl["latitude"].values.astype(np.float32)
        lons = ds_pl["longitude"].values.astype(np.float32)
        return p_ref, lats, lons, t_arr, u_arr, v_arr, ts_arr, ps_arr, us_arr, vs_arr
    finally:
        ds_pl.close()
        ds_t2m.close()
        ds_sp.close()
        ds_u10.close()
        ds_v10.close()


# ================= PIPELINE UTAMA =================
def main():
    t0 = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    for old_file in os.listdir(OUT_DIR):
        if old_file.endswith((".png", ".json")):
            os.remove(os.path.join(OUT_DIR, old_file))

    primary_src, run_dt = find_latest_run()
    run_date = run_dt.strftime("%Y%m%d")
    run_hour = run_dt.hour
    init_time = run_dt.strftime("%Y-%m-%d %H:%M UTC")
    version_tag = run_dt.strftime("%Y%m%d%H")

    cam_palette = build_palette(YLGNBU_STOPS, COLOR_BINS)

    p_fac_cache = None
    lut = None
    bounds = [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]]
    steps_map = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(download_step, s, run_date, run_hour, primary_src): s
            for s in STEPS
        }
        for fut in as_completed(futures):
            step, pl_file, sfc_file = fut.result()
            try:
                (
                    p_ref, lats, lons,
                    t_arr, u_arr, v_arr, ts_arr, ps_arr, us_arr, vs_arr,
                ) = read_step_arrays(pl_file, sfc_file)
            finally:
                for f in (pl_file, sfc_file):
                    if os.path.exists(f):
                        os.remove(f)

            if p_fac_cache is None:
                p_fac_cache = (np.float32(1000.0) / p_ref) ** np.float32(287.0 / 1004.5)
                lut = build_mercator_lut(lats, lons)
                bounds = lut[5]

            dp_pt, uf_pt, vf_pt = compute_cam_and_flux(
                p_ref, p_fac_cache, PT_LEVELS, ps_arr, ts_arr, us_arr, vs_arr, t_arr, u_arr, v_arr
            )

            valid_dt = run_dt + timedelta(hours=step)
            entry = {"time": f"{valid_dt:%Y-%m-%d %H:%M UTC} (+{step:03d}h)"}

            for idx, pt in enumerate(PT_LEVELS):
                key = f"cam_{int(pt)}"
                png_name = f"{key}_{step:03d}.png"
                save_palette_png(
                    dp_pt[idx], lut, cam_palette, os.path.join(OUT_DIR, png_name)
                )
                entry[key] = f"data/{png_name}"

                flux_name = f"flux_{int(pt)}_{step:03d}.json"
                save_flux_json(
                    uf_pt[idx], vf_pt[idx], lats, lons, os.path.join(OUT_DIR, flux_name)
                )
                entry[f"flux_{int(pt)}"] = f"data/{flux_name}"

            steps_map[step] = entry
            print(f"  ✓ Step +{step:03d} jam (CAM + Flux) selesai", flush=True)

    layers = {
        f"cam_{int(pt)}": {
            "label": f"CAM θ = {int(pt)} K (hPa)",
            "vmin": int(CAM_VMIN),
            "vmax": int(CAM_VMAX),
            "ticks": CAM_TICKS,
            "gradient": "linear-gradient(to right,#ffffd9,#c7e9b4,#41b6c4,#225ea8,#081d58)",
        }
        for pt in PT_LEVELS
    }

    manifest = {
        "v": version_tag,
        "updated_at": init_time,
        "bounds": bounds,
        "layers": layers,
        "steps": [steps_map[s] for s in sorted(steps_map)],
    }

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, separators=(",", ":"))

    total_kb = sum(
        os.path.getsize(os.path.join(OUT_DIR, fn))
        for fn in os.listdir(OUT_DIR)
    ) / 1024.0
    print(
        f"Selesai dalam {time.perf_counter() - t0:.1f} detik | "
        f"Total ukuran web/data: {total_kb:.0f} KB",
        flush=True,
    )


if __name__ == "__main__":
    main()
