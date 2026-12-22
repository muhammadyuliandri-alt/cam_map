import os
import json
import shutil
import hashlib
import argparse
from datetime import datetime
import numpy as np
import xarray as xr
import rioxarray  # noqa: F401
import matplotlib.pyplot as plt
from numba import njit
from ecmwf.opendata import Client

# ================= KONFIGURASI =================
OUT_DIR = "web/data"
CACHE_DIR = "cache_cam"
CACHE_PREFIX = "ifs-cam-"

# Domain peta: [lat_min, lat_max], [lon_min, lon_max]
LAT_MIN, LAT_MAX = -15.0, 60.0
LON_MIN, LON_MAX = 70.0, 160.0

# Level suhu potensial (K) yang akan dihitung & ditampilkan di dropdown
PT_LEVELS = np.array([280.0, 290.0, 298.0, 300.0, 310.0], dtype=np.float32)

# Level tekanan ECMWF Open Data (urut bawah ke atas: 1000 -> 50 hPa)
P_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]

# 6 hari penuh per 3 jam (0, 3, 6, ..., 144 jam = 49 step)
STEPS = list(range(0, 145, 3))


# ================= HASH KONFIGURASI UNDUHAN =================
def get_cfg_hash():
    """Hash hanya parameter unduhan agar ubah warna/vmax/PT_LEVELS tidak unduh ulang."""
    payload = json.dumps(
        {
            "lat": [LAT_MIN, LAT_MAX],
            "lon": [LON_MIN, LON_MAX],
            "p_levels": P_LEVELS,
            "steps": STEPS,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


# ================= RUMUS CAM (TERJEMAHAN PERSIS FORTRAN) =================
@njit
def compute_cam_dp(p_ref, pt_ref, ps, ts, t):
    """
    Input:
      p_ref  : (nz,) hPa, urut bawah -> atas (1000 -> 50)
      pt_ref : (nz_pt,) K
      ps     : (ny, nx) hPa
      ts     : (ny, nx) K
      t      : (nz, ny, nx) K
    Output:
      dp_pt  : (nz_pt, ny, nx) hPa
    """
    rdvcp = 287.0 / 1004.5
    p0 = 1000.0
    nz, ny, nx = t.shape
    nz_pt = pt_ref.shape[0]

    dp_pt = np.zeros((nz_pt, ny, nx), dtype=np.float32)

    for j in range(ny):
        for i in range(nx):
            ps_ij = ps[j, i]
            pts_ij = ts[j, i] * (p0 / ps_ij) ** rdvcp

            # 1. Hitung pt di tiap level (calc_pt.f90)
            pt_col = np.empty(nz, dtype=np.float32)
            for k in range(nz):
                pt_col[k] = t[k, j, i] * (p0 / p_ref[k]) ** rdvcp

            # 2. Cari level terbawah di atas permukaan & koreksi inversi (pt_ground.f90)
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
                pts_ij = pt_col[idx_rev] - 0.01
                if rev >= 2:
                    for k in range(idx_rev - 1, -1, -1):
                        pt_col[k] = pt_col[k + 1] - 0.01
                    pts_ij = pt_col[0] - 0.01

            # 3. Bangun profil kerja ptwk[0..nz] (convert.f90)
            ptwk = np.empty(nz + 1, dtype=np.float32)
            ptwk[1:] = pt_col
            for k in range(0, ks + 1):
                ptwk[k] = pts_ij

            # 4. Interpolasi p_pt dan hitung dp = ps - p_pt (convert.f90 & calc_dp.f90)
            for m in range(nz_pt):
                target_pt = pt_ref[m]
                if ptwk[ks] <= target_pt:
                    p_pt = ps_ij
                    for kk in range(ks, nz):
                        a = (ptwk[kk] - target_pt) * (ptwk[kk + 1] - target_pt)
                        if a <= 0.0:
                            denom = ptwk[kk + 1] - ptwk[kk]
                            if denom == 0.0:
                                w1, w2 = 0.5, 0.5
                            else:
                                w1 = (ptwk[kk + 1] - target_pt) / denom
                                w2 = (target_pt - ptwk[kk]) / denom

                            if kk == 0:
                                p1 = ps_ij
                            else:
                                p1 = ps_ij if ps_ij <= p_ref[kk - 1] else p_ref[kk - 1]
                            p2 = p_ref[kk]
                            p_pt = w1 * p1 + w2 * p2
                            break
                    dp = ps_ij - p_pt
                    dp_pt[m, j, i] = dp if dp >= 0.0 else 0.0
                else:
                    dp_pt[m, j, i] = 0.0

    return dp_pt


# ================= FUNGSI SIMPAN PNG (EPSG:3857) =================
def save_overlay_png(data_2d, lats, lons, out_path, vmin=0.0, vmax=400.0):
    da = xr.DataArray(
        data_2d,
        coords={"y": lats, "x": lons},
        dims=("y", "x"),
    )
    da = da.rio.write_crs("EPSG:4326")
    da_3857 = da.rio.reproject("EPSG:3857")
    arr = da_3857.values

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_under(alpha=0.0)
    plt.imsave(out_path, arr, cmap=cmap, vmin=vmin + 1.0, vmax=vmax)


# ================= MODE 1: CEK SIKLUS TERBARU =================
def check_latest():
    client = Client(source="ecmwf")
    run_dt = client.latest(
        stream="oper",
        type="fc",
        step=max(STEPS),
        param="t",
        levtype="pl",
        levelist=P_LEVELS,
    )
    init_tag = run_dt.strftime("%Y%m%d-%H")
    cache_key = f"{CACHE_PREFIX}{get_cfg_hash()}-{init_tag}"
    print(f"Siklus terbaru CAM: {run_dt:%Y-%m-%d %H:%M UTC} | key={cache_key}", flush=True)

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a") as f:
            f.write(f"init_tag={init_tag}\n")
            f.write(f"cleanup_prefix={CACHE_PREFIX}\n")
            f.write(f"cache_key={cache_key}\n")


# ================= MODE 2: UNDUH & POTONG KE CACHE (.npz) =================
def download_and_cache(init_tag=None):
    if os.path.isdir(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)

    client = Client(source="ecmwf")
    if init_tag:
        run_dt = datetime.strptime(init_tag, "%Y%m%d-%H")
    else:
        run_dt = client.latest(
            stream="oper",
            type="fc",
            step=max(STEPS),
            param="t",
            levtype="pl",
            levelist=P_LEVELS,
        )
    run_date = run_dt.strftime("%Y%m%d")
    run_hour = run_dt.hour
    print(f"Mengunduh CAM siklus {run_dt:%Y-%m-%d %H:%M UTC} ({len(STEPS)} step)...", flush=True)

    meta = {
        "updated_at": f"{run_dt:%Y-%m-%d %H:%M} UTC",
        "init_tag": run_dt.strftime("%Y%m%d-%H"),
        "p_ref": None,
        "lats": None,
        "lons": None,
        "steps": [],
    }

    for step in STEPS:
        pl_file = f"ifs_pl_{step:03d}.grib2"
        sfc_file = f"ifs_sfc_{step:03d}.grib2"
        print(f"  [download] CAM step +{step:03d} jam...", flush=True)

        try:
            client.retrieve(
                date=run_date, time=run_hour,
                stream="oper", type="fc", step=step,
                param="t", levtype="pl", levelist=P_LEVELS,
                target=pl_file,
            )
            client.retrieve(
                date=run_date, time=run_hour,
                stream="oper", type="fc", step=step,
                param=["2t", "sp"], levtype="sfc",
                target=sfc_file,
            )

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
                lat_slice = (
                    slice(LAT_MAX, LAT_MIN)
                    if ds_pl.latitude[0] > ds_pl.latitude[-1]
                    else slice(LAT_MIN, LAT_MAX)
                )
                ds_pl = ds_pl.sel(latitude=lat_slice, longitude=slice(LON_MIN, LON_MAX))
                ds_t2m = ds_t2m.sel(latitude=lat_slice, longitude=slice(LON_MIN, LON_MAX))
                ds_sp = ds_sp.sel(latitude=lat_slice, longitude=slice(LON_MIN, LON_MAX))
                ds_pl = ds_pl.sortby("isobaricInhPa", ascending=False)

                t_arr = ds_pl["t"].transpose("isobaricInhPa", "latitude", "longitude").values.astype(np.float32)
                t2m_key = "t2m" if "t2m" in ds_t2m else "2t"
                ts_arr = ds_t2m[t2m_key].transpose("latitude", "longitude").values.astype(np.float32)
                ps_arr = (ds_sp["sp"].transpose("latitude", "longitude").values / 100.0).astype(np.float32)

                if meta["p_ref"] is None:
                    meta["p_ref"] = ds_pl["isobaricInhPa"].values.astype(np.float32).tolist()
                    meta["lats"] = ds_pl["latitude"].values.astype(np.float32).tolist()
                    meta["lons"] = ds_pl["longitude"].values.astype(np.float32).tolist()

                valid_time = np.datetime_as_string(ds_pl.valid_time.values, unit="m").replace("T", " ") + " UTC"
            finally:
                ds_pl.close()
                ds_t2m.close()
                ds_sp.close()
        finally:
            for fp in (pl_file, sfc_file):
                if os.path.exists(fp):
                    os.remove(fp)

        npz_name = f"step_{step:03d}.npz"
        np.savez(os.path.join(CACHE_DIR, npz_name), t=t_arr, ts=ts_arr, ps=ps_arr)
        meta["steps"].append({"step": step, "valid_time": valid_time, "file": npz_name})

    with open(os.path.join(CACHE_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("Unduh & potong data CAM selesai.", flush=True)


# ================= MODE 3: HITUNG CAM & RENDER PNG DARI CACHE =================
def process_from_cache():
    os.makedirs(OUT_DIR, exist_ok=True)
    for old_file in os.listdir(OUT_DIR):
        if old_file.endswith(".png") or old_file == "manifest.json":
            os.remove(os.path.join(OUT_DIR, old_file))

    with open(os.path.join(CACHE_DIR, "meta.json")) as f:
        meta = json.load(f)

    p_ref = np.array(meta["p_ref"], dtype=np.float32)
    lats = np.array(meta["lats"], dtype=np.float32)
    lons = np.array(meta["lons"], dtype=np.float32)

    manifest = {
        "updated_at": meta["updated_at"],
        "bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]],
        "layers": {
            f"cam_{int(pt)}": {
                "label": f"CAM θ={int(pt)} K (hPa)",
                "vmin": 0,
                "vmax": 400,
                "ticks": [0, 100, 200, 300, 400],
                "gradient": "linear-gradient(to right, #ffffd9, #7fcdbb, #1d91c0, #081d58)",
            }
            for pt in PT_LEVELS
        },
        "steps": [],
    }

    for item in meta["steps"]:
        step = item["step"]
        with np.load(os.path.join(CACHE_DIR, item["file"])) as d:
            t_arr = d["t"]
            ts_arr = d["ts"]
            ps_arr = d["ps"]

        dp_pt = compute_cam_dp(p_ref, PT_LEVELS, ps_arr, ts_arr, t_arr)
        step_entry = {"time": item["valid_time"]}
        for idx, pt in enumerate(PT_LEVELS):
            key = f"cam_{int(pt)}"
            png_name = f"{key}_{step:03d}.png"
            save_overlay_png(dp_pt[idx], lats, lons, os.path.join(OUT_DIR, png_name), vmin=0, vmax=400)
            step_entry[key] = f"data/{png_name}"
        manifest["steps"].append(step_entry)
        print(f"  ✓ CAM step +{step:03d} jam selesai", flush=True)

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Selesai! Semua gambar CAM berhasil dibuat.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--process", action="store_true")
    parser.add_argument("--init-tag", type=str, default=None)
    args = parser.parse_args()

    if args.check:
        check_latest()
    elif args.download:
        download_and_cache(args.init_tag)
    elif args.process:
        process_from_cache()
    else:
        download_and_cache()
        process_from_cache()


if __name__ == "__main__":
    main()
