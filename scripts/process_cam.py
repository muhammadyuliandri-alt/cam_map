import json
import os
import glob
import numpy as np
import xarray as xr
import rioxarray
import matplotlib.pyplot as plt
from ecmwf.opendata import Client

# 1. Siapkan folder output untuk website
out_dir = "web/data"
os.makedirs(out_dir, exist_ok=True)

client = Client(source="ecmwf")
steps = [0, 12, 24]  # Untuk tes awal (nanti bisa ditambah sampai 240)
levels = [1000, 925, 850, 700, 500]  # Pressure levels (hPa)

manifest = {
    "updated_at": "",
    "bounds": [[-15.0, 70.0], [60.0, 160.0]],  # Domain Asia Timur - Tenggara
    "layers": {
        "cam": {
            "label": "Tes: Suhu 850 hPa (°C)",
            "vmin": -20,
            "vmax": 30,
            "gradient": "linear-gradient(to right, #313695, #74add1, #ffffbf, #f46d43, #a50026)"
        }
    },
    "steps": []
}

for step in steps:
    grib_file = f"ifs_t_{step:03d}.grib2"
    print(f"Mengunduh IFS T pressure levels untuk step +{step} jam...")

    # Unduh data suhu (t) pada pressure levels (pl)
    client.retrieve(
        step=step,
        type="fc",
        param="t",
        levtype="pl",
        levelist=levels,
        target=grib_file,
    )

    # Buka GRIB2 dengan xarray + cfgrib
    ds = xr.open_dataset(grib_file, engine="cfgrib")
    ds = ds.sortby(["latitude", "longitude"])

    # Simpan info waktu run dari step 0
    if step == 0:
        manifest["updated_at"] = str(ds.time.values)[:16].replace("T", " ") + " UTC"

    valid_time = str(ds.valid_time.values)[:16].replace("T", " ") + " UTC"

    # Potong wilayah (lat -15 s/d 60, lon 70 s/d 160)
    # Sementara ambil level 850 hPa dan ubah Kelvin -> Celsius
    t850 = ds["t"].sel(
        isobaricInhPa=850,
        latitude=slice(-15, 60),
        longitude=slice(70, 160)
    ) - 273.15

    # Reproyeksi ke Web Mercator (EPSG:3857) agar pas di Leaflet
    t850 = t850.rio.set_spatial_dims(x_dim="longitude", y_dim="latitude")
    t850 = t850.rio.write_crs("EPSG:4326")
    t850_3857 = t850.rio.reproject("EPSG:3857")

    # Simpan sebagai PNG
    png_name = f"cam_{step:03d}.png"
    plt.imsave(
        os.path.join(out_dir, png_name),
        t850_3857.values,
        cmap="RdYlBu_r",
        vmin=-20,
        vmax=30
    )

    manifest["steps"].append({
        "time": valid_time,
        "cam": f"data/{png_name}"
    })

    # Tutup dataset & hapus file GRIB2 agar disk GitHub tidak penuh
    ds.close()
    for f in glob.glob(f"{grib_file}*"):
        os.remove(f)

# Simpan manifest.json
with open(os.path.join(out_dir, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

print("Selesai! Semua gambar dan manifest.json berhasil dibuat.")
