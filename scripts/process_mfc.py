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
from ecmwf.opendata import Client

# ================= KONFIGURASI =================
OUT_DIR = "web_mfc/data"
CACHE_DIR = "cache_mfc"
CACHE_PREFIX = "ifs-mfc-"

# Samakan domain & rentang waktu dengan scripts/process_cam.py
LAT_MIN, LAT_MAX = -15.0, 60.0
LON_MIN, LON_MAX = 70.0, 160.0
STEPS = list(range(0, 145, 3))  # 6 hari per 3 jam (49 step)

# True  : hitung MFC 925 hPa, MFC 850 hPa, dan VIMFC 1000–300 hPa (8 level)
# False : hanya MFC 925 & 850 hPa (unduhan jauh lebih cepat)
INCLUDE_VIMFC = True
MFC_SINGLE_LEVELS = [925, 850]
MFC_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300] if INCLUDE_VIMFC else MFC_SINGLE_LEVELS

# Pengaturan panah vektor (stride 12 pada grid 0.25° = spasi 3.0°)
INCLUDE_VECTORS = True
VECTOR_STRIDE = 12

# Skala warna divergen BrBG (coklat = divergensi, hijau-biru = konvergensi)
MFC_VMIN, MFC_VMAX, MFC_TICKS, MFC_DEADBAND = -10.0, 10.0, [-10, -5, 0, 5, 10], 0.5
VIMFC_VMIN, VIMFC_VMAX, VIMFC_TICKS, VIMFC_DEADBAND = -60.0, 60.0, [-60, -30, 0, 30, 60], 5.0
BRBG_GRADIENT = "linear-gradient(to right, #8c510a, #d8b365, #f5f5f5, #5ab4ac, #01665e)"


# ================= HASH KONFIGURASI UNDUHAN =================
def get_cfg_hash():
    """Ubah warna, vmax, deadband, atau VECTOR_STRIDE tidak memicu unduh ulang."""
    payload = json.dumps(
        {
            "lat": [LAT_MIN, LAT_MAX],
            "lon": [LON_MIN, LON_MAX],
            "mfc_levels": MFC_LEVELS,
            "steps": STEPS,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


# ================= RUMUS MFC, VIMFC & IVT (KOORDINAT BOLA) =================
def compute_mfc_3d(q_kg, u, v, lats_deg, lons_deg):
    a = np.float64(6371000.0)
    lat_rad = np.deg2rad(lats_deg.astype(np.float64))
    lon_rad = np.deg2rad(lons_deg.astype(np.float64))
    cos_lat = np.cos(lat_rad)[None, :, None]

    qu = q_kg.astype(np.float64) * u.astype(np.float64)
    qv_cos = q_kg.astype(np.float64) * v.astype(np.float64) * cos_lat

    dqu_dlon = np.gradient(qu, lon_rad, axis=2)
    dqvcos_dlat = np.gradient(qv_cos, lat_rad, axis=1)

    mfc = -(dqu_dlon + dqvcos_dlat) / (a * cos_lat)
    return mfc.astype(np.float32)


def integrate_vertical(field_3d, p_hpa, ps_hpa):
    g = np.float32(9.80665)
    p_pa = (p_hpa * 100.0).astype(np.float32)
    ps_pa = (ps_hpa * 100.0).astype(np.float32)

    nz, ny, nx = field_3d.shape
    integral = np.zeros((ny, nx), dtype=np.float32)
    has_layer = np.zeros((ny, nx), dtype=bool)

    for k in range(nz - 1):
        dp = p_pa[k] - p_pa[k + 1]
        valid = np.isfinite(field_3d[k]) & np.isfinite(field_3d[k + 1])
        slab = np.float32(0.5) * (
            np.where(valid, field_3d[k], np.float32(0.0))
            + np.where(valid, field_3d[k + 1], np.float32(0.0))
        ) * dp
        integral += slab
        has_layer |= valid

    for k in range(nz):
        is_lowest = (p_pa[k] <= ps_pa) & np.isfinite(field_3d[k])
        if k > 0:
            is_lowest &= (p_pa[k - 1] > ps_pa)
        if np.any(is_lowest):
            dp_bot = np.where(is_lowest, ps_pa - p_pa[k], np.float32(0.0))
            val_bot = np.where(is_lowest, field_3d[k], np.float32(0.0))
            integral += val_bot * dp_bot
            has_layer |= is_lowest

    return np.where(has_layer, integral / g, np.float32(np.nan))


# ================= SIMPAN PNG & VEKTOR JSON =================
def save_diverging_png(data_2d, lats, lons, out_path, vmin, vmax, deadband=0.0):
    da = xr.DataArray(
        data_2d[::-1, :],
        coords={"y": lats[::-1], "x": lons},
        dims=("y", "x"),
    )
    da = da.rio.write_crs("EPSG:4326")
    da = da.rio.write_nodata(np.nan)
    da_3857 = da.rio.reproject("EPSG:3857")
    arr = da_3857.values.astype(np.float32)

    arr = np.where(np.isfinite(arr) & (np.abs(arr) >= deadband), arr, np.nan)
    cmap = plt.get_cmap("BrBG").copy()
    cmap.set_bad(alpha=0.0)
    plt.imsave(out_path, arr, cmap=cmap, vmin=vmin, vmax=vmax)


def save_vector_json(u_2d, v_2d, stride, out_path):
    u_sub = u_2d[::stride, ::stride]
    v_sub = v_2d[::stride, ::stride]
    flat = []
    for j in range(u_sub.shape[0]):
        for i in range(u_sub.shape[1]):
            uv = float(u_sub[j, i])
            vv = float(v_sub[j, i])
            if np.isfinite(uv) and np.isfinite(vv):
                flat.append(round(uv, 1))
                flat.append(round(vv, 1))
            else:
                flat.append(None)
                flat.append(None)
    with open(out_path, "w") as f:
        json.dump(flat, f, separators=(",", ":"))


# ================= MODE 1: CEK SIKLUS TERBARU =================
def check_latest():
    client = Client(source="ecmwf")
    run_dt = client.latest(
        stream="oper",
        type="fc",
        step=max(STEPS),
        param=["q", "u", "v"],
        levtype="pl",
        levelist=MFC_LEVELS,
    )
    init_tag = run_dt.strftime("%Y%m%d-%H")
    cache_key = f"{CACHE_PREFIX}{get_cfg_hash()}-{init_tag}"
    print(f"Siklus terbaru MFC: {run_dt:%Y-%m-%d %H:%M UTC} | key={cache_key}", flush=True)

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
            param=["q", "u", "v"],
            levtype="pl",
            levelist=MFC_LEVELS,
        )
    run_date = run_dt.strftime("%Y%m%d")
    run_hour = run_dt.hour
    print(f"Mengunduh MFC siklus {run_dt:%Y-%m-%d %H:%M UTC} ({len(STEPS)} step)...", flush=True)

    meta = {
        "updated_at": f"{run_dt:%Y-%m-%d %H:%M} UTC",
        "init_tag": run_dt.strftime("%Y%m%d-%H"),
        "p_ref": None,
        "lats": None,
        "lons": None,
        "steps": [],
    }

    for step in STEPS:
        mfc_file = f"ifs_mfc_{step:03d}.grib2"
        sp_file = f"ifs_sp_{step:03d}.grib2"
        print(f"  [download] MFC step +{step:03d} jam...", flush=True)

        try:
            client.retrieve(
                date=run_date, time=run_hour,
                stream="oper", type="fc", step=step,
                param=["q", "u", "v"], levtype="pl", levelist=MFC_LEVELS,
                target=mfc_file,
            )
            client.retrieve(
                date=run_date, time=run_hour,
                stream="oper", type="fc", step=step,
                param="sp", levtype="sfc",
                target=sp_file,
            )

            ds_mfc = xr.open_dataset(mfc_file, engine="cfgrib", backend_kwargs={"indexpath": ""})
            ds_sp = xr.open_dataset(sp_file, engine="cfgrib", backend_kwargs={"indexpath": ""})
            try:
                ds_mfc = ds_mfc.sortby(["latitude", "longitude"]).sel(
                    latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX)
                )
                ds_sp = ds_sp.sortby(["latitude", "longitude"]).sel(
                    latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX)
                )
                ds_mfc = ds_mfc.sortby("isobaricInhPa", ascending=False)

                q_arr = ds_mfc["q"].transpose("isobaricInhPa", "latitude", "longitude").values.astype(np.float32)
                u_arr = ds_mfc["u"].transpose("isobaricInhPa", "latitude", "longitude").values.astype(np.float32)
                v_arr = ds_mfc["v"].transpose("isobaricInhPa", "latitude", "longitude").values.astype(np.float32)

                sp_key = "sp" if "sp" in ds_sp else list(ds_sp.data_vars)[0]
                ps_arr = (ds_sp[sp_key].transpose("latitude", "longitude").values / 100.0).astype(np.float32)

                if meta["p_ref"] is None:
                    meta["p_ref"] = ds_mfc["isobaricInhPa"].values.astype(np.float32).tolist()
                    meta["lats"] = ds_mfc["latitude"].values.astype(np.float32).tolist()
                    meta["lons"] = ds_mfc["longitude"].values.astype(np.float32).tolist()

                valid_time = np.datetime_as_string(ds_mfc.valid_time.values, unit="m").replace("T", " ") + " UTC"
            finally:
                ds_mfc.close()
                ds_sp.close()
        finally:
            for fp in (mfc_file, sp_file):
                if os.path.exists(fp):
                    os.remove(fp)

        npz_name = f"step_{step:03d}.npz"
        np.savez(os.path.join(CACHE_DIR, npz_name), q=q_arr, u=u_arr, v=v_arr, ps=ps_arr)
        meta["steps"].append({"step": step, "valid_time": valid_time, "file": npz_name})

    with open(os.path.join(CACHE_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("Unduh & potong data MFC selesai.", flush=True)


# ================= MODE 3: HITUNG MFC, VIMFC & VEKTOR DARI CACHE =================
def process_from_cache():
    os.makedirs(OUT_DIR, exist_ok=True)
    for old_file in os.listdir(OUT_DIR):
        if (
            old_file.endswith(".png")
            or (old_file.startswith("vec_") and old_file.endswith(".json"))
            or old_file == "mfc_manifest.json"
        ):
            os.remove(os.path.join(OUT_DIR, old_file))

    with open(os.path.join(CACHE_DIR, "meta.json")) as f:
        meta = json.load(f)

    mfc_p_ref = np.array(meta["p_ref"], dtype=np.float32)
    lats = np.array(meta["lats"], dtype=np.float32)
    lons = np.array(meta["lons"], dtype=np.float32)

    layers = {}
    for lvl in MFC_SINGLE_LEVELS:
        cfg = {
            "label": f"MFC {lvl} hPa (×10⁻⁴ g/kg/s)",
            "vmin": int(MFC_VMIN),
            "vmax": int(MFC_VMAX),
            "ticks": MFC_TICKS,
            "gradient": BRBG_GRADIENT,
        }
        if INCLUDE_VECTORS:
            cfg["vec_label"] = f"Fluks Lembap {lvl} hPa (ref 150 g/kg·m/s)"
            cfg["vec_ref"] = 150.0
            cfg["vec_min"] = 10.0
        layers[f"mfc_{lvl}"] = cfg

    if INCLUDE_VIMFC:
        cfg = {
            "label": "VIMFC 1000–300 hPa (mm/hari)",
            "vmin": int(VIMFC_VMIN),
            "vmax": int(VIMFC_VMAX),
            "ticks": VIMFC_TICKS,
            "gradient": BRBG_GRADIENT,
        }
        if INCLUDE_VECTORS:
            cfg["vec_label"] = "IVT 1000–300 hPa (ref 400 kg/m/s)"
            cfg["vec_ref"] = 400.0
            cfg["vec_min"] = 30.0
        layers["vimfc"] = cfg

    manifest = {
        "updated_at": meta["updated_at"],
        "bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]],
        "layers": layers,
        "steps": [],
    }
    if INCLUDE_VECTORS:
        manifest["vec_grid"] = {
            "lats": [round(float(x), 3) for x in lats[::VECTOR_STRIDE]],
            "lons": [round(float(x), 3) for x in lons[::VECTOR_STRIDE]],
        }

    for item in meta["steps"]:
        step = item["step"]
        with np.load(os.path.join(CACHE_DIR, item["file"])) as d:
            q_arr = d["q"]
            u_arr = d["u"]
            v_arr = d["v"]
            ps_arr = d["ps"]

        under_mask = mfc_p_ref[:, None, None] > ps_arr[None, :, :]
        q_masked = np.where(under_mask, np.float32(np.nan), q_arr)
        qu_masked = q_masked * u_arr
        qv_masked = q_masked * v_arr
        mfc_kg = compute_mfc_3d(q_masked, u_arr, v_arr, lats, lons)

        step_entry = {"time": item["valid_time"]}

        for lvl in MFC_SINGLE_LEVELS:
            matches = np.where(np.isclose(mfc_p_ref, lvl))[0]
            if len(matches) == 0:
                continue
            k = int(matches[0])
            key = f"mfc_{lvl}"
            png_name = f"{key}_{step:03d}.png"
            save_diverging_png(
                mfc_kg[k] * np.float32(1e7),
                lats, lons, os.path.join(OUT_DIR, png_name),
                vmin=MFC_VMIN, vmax=MFC_VMAX, deadband=MFC_DEADBAND,
            )
            step_entry[key] = f"data/{png_name}"

            if INCLUDE_VECTORS:
                vec_name = f"vec_{key}_{step:03d}.json"
                save_vector_json(
                    qu_masked[k] * np.float32(1000.0),
                    qv_masked[k] * np.float32(1000.0),
                    VECTOR_STRIDE,
                    os.path.join(OUT_DIR, vec_name),
                )
                step_entry[f"{key}_vec"] = f"data/{vec_name}"

        if INCLUDE_VIMFC:
            vimfc = integrate_vertical(mfc_kg, mfc_p_ref, ps_arr) * np.float32(86400.0)
            png_name = f"vimfc_{step:03d}.png"
            save_diverging_png(
                vimfc,
                lats, lons, os.path.join(OUT_DIR, png_name),
                vmin=VIMFC_VMIN, vmax=VIMFC_VMAX, deadband=VIMFC_DEADBAND,
            )
            step_entry["vimfc"] = f"data/{png_name}"

            if INCLUDE_VECTORS:
                ivt_u = integrate_vertical(qu_masked, mfc_p_ref, ps_arr)
                ivt_v = integrate_vertical(qv_masked, mfc_p_ref, ps_arr)
                vec_name = f"vec_vimfc_{step:03d}.json"
                save_vector_json(ivt_u, ivt_v, VECTOR_STRIDE, os.path.join(OUT_DIR, vec_name))
                step_entry["vimfc_vec"] = f"data/{vec_name}"

        manifest["steps"].append(step_entry)
        print(f"  ✓ MFC step +{step:03d} jam selesai", flush=True)

    with open(os.path.join(OUT_DIR, "mfc_manifest.json"), "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    print("Selesai! Semua gambar & vektor MFC berhasil dibuat.", flush=True)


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
