import os
import json
import shutil
import hashlib
import argparse
from datetime import datetime, timedelta
import numpy as np
import xarray as xr
import rioxarray  # noqa: F401
import matplotlib.pyplot as plt
from ecmwf.opendata import Client

# ================= KONFIGURASI =================
OUT_DIR = "web_efi/data"
CACHE_DIR = "cache_efi"
CACHE_PREFIX = "ifs-efi-"

# Samakan domain dengan scripts/process_cam.py & process_mfc.py
LAT_MIN, LAT_MAX = -15.0, 60.0
LON_MIN, LON_MAX = 70.0, 160.0

# Rentang harian EFI hujan (akumulasi 24 jam):
# 24 = Hari 1, 48 = Hari 2, ..., 144 = Hari 6
# Untuk sampai Hari 10, ubah ke: list(range(24, 241, 24))
DAILY_STEPS = [24, 48, 72, 96, 120, 144]

# Skala warna EFI hujan (0.0 sampai 1.0)
# Nilai < 0.5 dibuat transparan agar area normal tidak menutupi peta dasar
EFI_VMIN, EFI_VMAX = 0.0, 1.0
EFI_TICKS = [0.0, 0.5, 0.7, 0.8, 0.9, 1.0]
EFI_THRESHOLD = 0.5
EFI_GRADIENT = "linear-gradient(to right, #ffffcc, #ffeda0, #feb24c, #f03b20, #bd0026)"


def get_cfg_hash():
    payload = json.dumps(
        {
            "lat": [LAT_MIN, LAT_MAX],
            "lon": [LON_MIN, LON_MAX],
            "steps": DAILY_STEPS,
            "param": "tp",
            "type": "efi",
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def save_efi_png(data_2d, lats, lons, out_path, vmin=EFI_VMIN, vmax=EFI_VMAX, threshold=EFI_THRESHOLD):
    da = xr.DataArray(
        data_2d[::-1, :],
        coords={"y": lats[::-1], "x": lons},
        dims=("y", "x"),
    )
    da = da.rio.write_crs("EPSG:4326")
    da = da.rio.write_nodata(np.nan)
    da_3857 = da.rio.reproject("EPSG:3857")
    arr = da_3857.values.astype(np.float32)

    # Buat nilai di bawah ambang batas (0.5) transparan
    arr = np.where(np.isfinite(arr) & (arr >= threshold), arr, np.nan)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(alpha=0.0)
    plt.imsave(out_path, arr, cmap=cmap, vmin=vmin, vmax=vmax)


# ================= MODE 1: CEK SIKLUS TERBARU =================
def check_latest():
    client = Client(source="ecmwf")
    run_dt = client.latest(
        stream="enfo",
        type="efi",
        step=max(DAILY_STEPS),
        param="tp",
    )
    init_tag = run_dt.strftime("%Y%m%d-%H")
    cache_key = f"{CACHE_PREFIX}{get_cfg_hash()}-{init_tag}"
    print(f"Siklus terbaru EFI Hujan: {run_dt:%Y-%m-%d %H:%M UTC} | key={cache_key}", flush=True)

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
            stream="enfo",
            type="efi",
            step=max(DAILY_STEPS),
            param="tp",
        )
    run_date = run_dt.strftime("%Y%m%d")
    run_hour = run_dt.hour
    print(f"Mengunduh EFI Hujan (tp) siklus {run_dt:%Y-%m-%d %H:%M UTC}...", flush=True)

    meta = {
        "updated_at": f"{run_dt:%Y-%m-%d %H:%M} UTC",
        "init_tag": run_dt.strftime("%Y%m%d-%H"),
        "lats": None,
        "lons": None,
        "steps": [],
    }

    for step in DAILY_STEPS:
        grib_file = f"ifs_efi_tp_{step:03d}.grib2"
        print(f"  [download] EFI tp harian step +{step:03d} jam...", flush=True)
        try:
            client.retrieve(
                date=run_date,
                time=run_hour,
                stream="enfo",
                type="efi",
                step=step,
                param="tp",
                target=grib_file,
            )

            ds = xr.open_dataset(grib_file, engine="cfgrib", backend_kwargs={"indexpath": ""})
            try:
                ds = ds.sortby(["latitude", "longitude"]).sel(
                    latitude=slice(LAT_MIN, LAT_MAX),
                    longitude=slice(LON_MIN, LON_MAX),
                )
                var_name = list(ds.data_vars)[0]
                arr = ds[var_name].transpose("latitude", "longitude").values.astype(np.float32)

                if meta["lats"] is None:
                    meta["lats"] = ds["latitude"].values.astype(np.float32).tolist()
                    meta["lons"] = ds["longitude"].values.astype(np.float32).tolist()

                valid_dt = run_dt + timedelta(hours=step)
                valid_time = valid_dt.strftime("%Y-%m-%d %H:%M UTC")
            finally:
                ds.close()
        finally:
            if os.path.exists(grib_file):
                os.remove(grib_file)

        npz_name = f"step_{step:03d}.npz"
        np.savez(os.path.join(CACHE_DIR, npz_name), efi=arr)
        meta["steps"].append({"step": step, "valid_time": valid_time, "file": npz_name})

    with open(os.path.join(CACHE_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("Unduh & potong data EFI Hujan selesai.", flush=True)


# ================= MODE 3: BUAT PNG & MANIFEST DARI CACHE =================
def process_from_cache():
    os.makedirs(OUT_DIR, exist_ok=True)
    for old_file in os.listdir(OUT_DIR):
        if old_file.endswith(".png") or old_file == "efi_manifest.json":
            os.remove(os.path.join(OUT_DIR, old_file))

    with open(os.path.join(CACHE_DIR, "meta.json")) as f:
        meta = json.load(f)

    lats = np.array(meta["lats"], dtype=np.float32)
    lons = np.array(meta["lons"], dtype=np.float32)

    manifest = {
        "updated_at": meta["updated_at"],
        "bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]],
        "layers": {
            "efi_tp": {
                "label": "EFI Hujan Harian (0–1)",
                "vmin": EFI_VMIN,
                "vmax": EFI_VMAX,
                "ticks": EFI_TICKS,
                "gradient": EFI_GRADIENT,
            }
        },
        "steps": [],
    }

    for item in meta["steps"]:
        step = item["step"]
        with np.load(os.path.join(CACHE_DIR, item["file"])) as d:
            arr = d["efi"]

        png_name = f"efi_tp_{step:03d}.png"
        save_efi_png(arr, lats, lons, os.path.join(OUT_DIR, png_name))

        manifest["steps"].append({
            "time": item["valid_time"],
            "efi_tp": f"data/{png_name}",
        })
        print(f"  ✓ EFI tp step +{step:03d} jam selesai", flush=True)

    with open(os.path.join(OUT_DIR, "efi_manifest.json"), "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    print("Selesai! Semua gambar EFI Hujan berhasil dibuat.", flush=True)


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
