from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio


def find_tif(project_root: Path) -> Path:
    candidates = [
        project_root / "can_wind_capacity-factor_IEC2.tif",
        project_root / "CAN_capacity-factor_IEC2.tif",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("未找到 can_wind_capacity-factor_IEC2.tif 或 CAN_capacity-factor_IEC2.tif")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    tif_path = find_tif(project_root)
    out_png = Path(__file__).resolve().with_name(tif_path.stem + ".png")

    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(float)
        nodata = src.nodata

    mask = np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        mask &= arr != nodata

    arr[~mask] = np.nan
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        raise ValueError("栅格中没有可用的有效像元")

    vmin = float(np.nanpercentile(arr, 2))
    vmax = float(np.nanpercentile(arr, 98))
    if np.isclose(vmin, vmax):
        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr) + 1e-6)

    plt.figure(figsize=(14, 8), dpi=200)
    im = plt.imshow(arr, cmap="viridis", vmin=vmin, vmax=vmax)
    plt.axis("off")
    cbar = plt.colorbar(im, fraction=0.03, pad=0.02)
    cbar.set_label("Wind Capacity Factor")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0)
    plt.close()

    print(f"input tif: {tif_path}")
    print(f"output png: {out_png}")


if __name__ == "__main__":
    main()
