import os
import json
import numpy as np
import xarray as xr
import rioxarray  # noqa: F401
import matplotlib.pyplot as plt
from numba import njit
from ecmwf.opendata import Client

# ================= KONFIGURASI =================
OUT_DIR = "web/data"
os.makedirs(OUT_DIR, exist_ok=True)

# Domain peta: [lat_min, lat_max], [lon_min, lon_max]
LAT_MIN, LAT_MAX = -15.0, 60.0
LON_MIN, LON_MAX = 70.0, 160.0

# Level suhu potensial (K) yang akan dihitung & ditampilkan di dropdown
PT_LEVELS = np.array([280.0, 290.0, 300.0, 310.0], dtype=np.float32)

# Level tekanan ECMWF Open Data (diurutkan dari bawah ke atas: 1000 -> 50 hPa)
P_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]

# Untuk tes awal pakai 0–72 jam per 12 jam (cepat, ~2 menit).
# Jika sudah berhasil, ganti ke 85 step penuh:
# STEPS = list(range(0, 145, 3)) + list(range(150, 361, 6))
STEPS = [0, 12, 24, 36, 48, 60, 72]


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
                    ks = k  # 0-based (setara k-1 di Fortran 1-based)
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

    # Nilai 0 (tidak ada massa udara dingin) dibuat transparan
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_under(alpha=0.0)

    plt.imsave(out_path, arr, cmap=cmap, vmin=vmin + 1.0, vmax=vmax)


# ================= PIPELINE UTAMA =================
def main():
    client = Client(source="ecmwf")
    p_ref = np.array(P_LEVELS, dtype=np.float32)

    manifest = {
        "updated_at": "",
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

    for step in STEPS:
        pl_file = f"ifs_pl_{step:03d}.grib2"
        sfc_file = f"ifs_sfc_{step:03d}.grib2"

        print(f"Mengunduh IFS step +{step:03d} jam...")
        client.retrieve(
            stream="oper", type="fc", step=step,
            param="t", levtype="pl", levelist=P_LEVELS, target=pl_file,
        )
        client.retrieve(
            stream="oper", type="fc", step=step,
            param=["2t", "sp"], levtype="sfc", target=sfc_file,
        )

        # Baca & potong ke wilayah peta
        ds_pl = xr.open_dataset(pl_file, engine="cfgrib")
        ds_sfc = xr.open_dataset(sfc_file, engine="cfgrib")

        # Pastikan urutan lintang Utara -> Selatan atau sesuai slice
        lat_slice = slice(LAT_MAX, LAT_MIN) if ds_pl.latitude[0] > ds_pl.latitude[-1] else slice(LAT_MIN, LAT_MAX)
        ds_pl = ds_pl.sel(latitude=lat_slice, longitude=slice(LON_MIN, LON_MAX))
        ds_sfc = ds_sfc.sel(latitude=lat_slice, longitude=slice(LON_MIN, LON_MAX))

        # Urutkan level tekanan dari 1000 hPa -> 50 hPa
        ds_pl = ds_pl.sortby("isobaricInhPa", ascending=False)

        t_arr = ds_pl["t"].values.astype(np.float32)
        ts_arr = ds_sfc["t2m"].values.astype(np.float32)
        ps_arr = (ds_sfc["sp"].values / 100.0).astype(np.float32)  # Pa -> hPa

        lats = ds_pl.latitude.values
        lons = ds_pl.longitude.values

        # Hitung CAM (dp_pt)
        dp_pt = compute_cam_dp(p_ref, PT_LEVELS, ps_arr, ts_arr, t_arr)

        # Catat waktu
        valid_time = np.datetime_as_string(ds_pl.valid_time.values, unit="m").replace("T", " ") + " UTC"
        if not manifest["updated_at"]:
            init_time = np.datetime_as_string(ds_pl.time.values, unit="m").replace("T", " ") + " UTC"
            manifest["updated_at"] = init_time

        step_entry = {"time": valid_time}
        for idx, pt in enumerate(PT_LEVELS):
            key = f"cam_{int(pt)}"
            png_name = f"{key}_{step:03d}.png"
            save_overlay_png(dp_pt[idx], lats, lons, os.path.join(OUT_DIR, png_name), vmin=0, vmax=400)
            step_entry[key] = f"data/{png_name}"

        manifest["steps"].append(step_entry)

        ds_pl.close()
        ds_sfc.close()
        for f in [pl_file, sfc_file]:
            if os.path.exists(f):
                os.remove(f)

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Selesai! Semua gambar CAM berhasil dibuat.")


if __name__ == "__main__":
    main()
