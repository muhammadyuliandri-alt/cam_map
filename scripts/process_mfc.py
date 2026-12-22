import os
import json
import numpy as np
import xarray as xr
import rioxarray  # noqa: F401
import matplotlib.pyplot as plt
from ecmwf.opendata import Client

# ================= KONFIGURASI =================
OUT_DIR = "web_mfc/data"
os.makedirs(OUT_DIR, exist_ok=True)

# Samakan domain & rentang waktu dengan scripts/process_cam.py
LAT_MIN, LAT_MAX = -15.0, 60.0
LON_MIN, LON_MAX = 70.0, 160.0
# 6 hari penuh per 3 jam (0, 3, 6, ..., 144 jam = 49 step)
STEPS = list(range(0, 145, 3))

# True  : hitung MFC 925 hPa, MFC 850 hPa, dan VIMFC 1000–300 hPa (8 level)
# False : hanya MFC 925 & 850 hPa (unduhan jauh lebih cepat)
INCLUDE_VIMFC = True
MFC_SINGLE_LEVELS = [925, 850]
MFC_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300] if INCLUDE_VIMFC else MFC_SINGLE_LEVELS

# Skala warna divergen BrBG (coklat = divergensi, hijau-biru = konvergensi)
MFC_VMIN, MFC_VMAX, MFC_TICKS, MFC_DEADBAND = -10.0, 10.0, [-10, -5, 0, 5, 10], 0.5
VIMFC_VMIN, VIMFC_VMAX, VIMFC_TICKS, VIMFC_DEADBAND = -60.0, 60.0, [-60, -30, 0, 30, 60], 5.0
BRBG_GRADIENT = "linear-gradient(to right, #8c510a, #d8b365, #f5f5f5, #5ab4ac, #01665e)"


# ================= RUMUS MFC & VIMFC (KOORDINAT BOLA) =================
def compute_mfc_3d(q_kg, u, v, lats_deg, lons_deg):
    """
    Hitung MFC = -div(q * V) di tiap level tekanan (kg/kg/s).
    Asumsi lats_deg (S->N) dan lons_deg (W->E) sudah terurut menaik.
    """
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


def compute_vimfc(mfc_kg, mfc_p_hpa, ps_hpa):
    """
    Integrasi vertikal MFC dari 300 hPa ke permukaan ps (tanpa ekstrapolasi bawah tanah).
    Satuan: mm/hari (positif = konvergensi, negatif = divergensi).
    """
    g = np.float32(9.80665)
    sec_per_day = np.float32(86400.0)
    p_pa = (mfc_p_hpa * 100.0).astype(np.float32)  # urut turun: 100000 -> 30000 Pa
    ps_pa = (ps_hpa * 100.0).astype(np.float32)

    nz, ny, nx = mfc_kg.shape
    integral = np.zeros((ny, nx), dtype=np.float32)
    has_layer = np.zeros((ny, nx), dtype=bool)

    for k in range(nz - 1):
        dp = p_pa[k] - p_pa[k + 1]
        valid = np.isfinite(mfc_kg[k]) & np.isfinite(mfc_kg[k + 1])
        slab = np.float32(0.5) * (
            np.where(valid, mfc_kg[k], np.float32(0.0))
            + np.where(valid, mfc_kg[k + 1], np.float32(0.0))
        ) * dp
        integral += slab
        has_layer |= valid

    for k in range(nz):
        is_lowest = (p_pa[k] <= ps_pa) & np.isfinite(mfc_kg[k])
        if k > 0:
            is_lowest &= (p_pa[k - 1] > ps_pa)
        if np.any(is_lowest):
            dp_bot = np.where(is_lowest, ps_pa - p_pa[k], np.float32(0.0))
            val_bot = np.where(is_lowest, mfc_kg[k], np.float32(0.0))
            integral += val_bot * dp_bot
            has_layer |= is_lowest

    out = (integral / g) * sec_per_day
    return np.where(has_layer, out, np.float32(np.nan))


# ================= FUNGSI SIMPAN PNG (EPSG:3857) =================
def save_diverging_png(data_2d, lats, lons, out_path, vmin, vmax, deadband=0.0):
    # Balik lintang ke Utara -> Selatan agar seragam dengan process_cam.py
    da = xr.DataArray(
        data_2d[::-1, :],
        coords={"y": lats[::-1], "x": lons},
        dims=("y", "x"),
    )
    da = da.rio.write_crs("EPSG:4326")
    da = da.rio.write_nodata(np.nan)
    da_3857 = da.rio.reproject("EPSG:3857")
    arr = da_3857.values.astype(np.float32)

    # Nilai mendekati 0 serta area NaN/bawah permukaan dibuat transparan
    arr = np.where(np.isfinite(arr) & (np.abs(arr) >= deadband), arr, np.nan)
    cmap = plt.get_cmap("BrBG").copy()
    cmap.set_bad(alpha=0.0)
    plt.imsave(out_path, arr, cmap=cmap, vmin=vmin, vmax=vmax)


# ================= PIPELINE UTAMA =================
def main():
    client = Client(source="ecmwf")

    # Kunci ke 1 siklus oper (00Z/12Z) terbaru yang tersedia untuk seluruh step MFC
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
    print(f"Siklus IFS MFC: {run_dt:%Y-%m-%d %H:%M UTC}", flush=True)

    layers = {}
    for lvl in MFC_SINGLE_LEVELS:
        layers[f"mfc_{lvl}"] = {
            "label": f"MFC {lvl} hPa (×10⁻⁴ g/kg/s)",
            "vmin": int(MFC_VMIN),
            "vmax": int(MFC_VMAX),
            "ticks": MFC_TICKS,
            "gradient": BRBG_GRADIENT,
        }
    if INCLUDE_VIMFC:
        layers["vimfc"] = {
            "label": "VIMFC 1000–300 hPa (mm/hari)",
            "vmin": int(VIMFC_VMIN),
            "vmax": int(VIMFC_VMAX),
            "ticks": VIMFC_TICKS,
            "gradient": BRBG_GRADIENT,
        }

    manifest = {
        "updated_at": "",
        "bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]],
        "layers": layers,
        "steps": [],
    }

    for step in STEPS:
        mfc_file = f"ifs_mfc_{step:03d}.grib2"
        sp_file = f"ifs_sp_{step:03d}.grib2"

        print(f"Mengunduh MFC step +{step:03d} jam...", flush=True)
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

                mfc_p_ref = ds_mfc["isobaricInhPa"].values.astype(np.float32)
                lats = ds_mfc["latitude"].values.astype(np.float32)
                lons = ds_mfc["longitude"].values.astype(np.float32)

                valid_time = np.datetime_as_string(ds_mfc.valid_time.values, unit="m").replace("T", " ") + " UTC"
                if not manifest["updated_at"]:
                    init_time = np.datetime_as_string(ds_mfc.time.values, unit="m").replace("T", " ") + " UTC"
                    manifest["updated_at"] = init_time
            finally:
                ds_mfc.close()
                ds_sp.close()
        finally:
            for fp in (mfc_file, sp_file):
                if os.path.exists(fp):
                    os.remove(fp)

        # Masking area di bawah permukaan tanah sebelum menghitung gradien
        under_mask = mfc_p_ref[:, None, None] > ps_arr[None, :, :]
        q_masked = np.where(under_mask, np.float32(np.nan), q_arr)
        mfc_kg = compute_mfc_3d(q_masked, u_arr, v_arr, lats, lons)

        step_entry = {"time": valid_time}

        # MFC per level (konversi kg/kg/s -> ×10⁻⁴ g/kg/s)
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

        # VIMFC 1000–300 hPa (mm/hari)
        if INCLUDE_VIMFC:
            vimfc = compute_vimfc(mfc_kg, mfc_p_ref, ps_arr)
            png_name = f"vimfc_{step:03d}.png"
            save_diverging_png(
                vimfc,
                lats, lons, os.path.join(OUT_DIR, png_name),
                vmin=VIMFC_VMIN, vmax=VIMFC_VMAX, deadband=VIMFC_DEADBAND,
            )
            step_entry["vimfc"] = f"data/{png_name}"

        manifest["steps"].append(step_entry)
        print(f"  ✓ MFC step +{step:03d} jam selesai", flush=True)

    with open(os.path.join(OUT_DIR, "mfc_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Selesai! Semua gambar MFC berhasil dibuat.", flush=True)


if __name__ == "__main__":
    main()
