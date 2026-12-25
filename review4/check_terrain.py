"""Check the Figure 1c terrain summary using the unbundled local UTM source grid."""

from pathlib import Path
import argparse
import csv
import hashlib

import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform
from rasterio.windows import from_bounds

SOURCE_SHA = "ad9f4843d48c0a398f327b9ab57b765ba8b75c4a2df3388ea26bd60b9067b29b"
SOURCE_PAGE = "https://www.ncdc.ac.cn/portal/emergency/download_emer_data/68be3002-a5ca-49e8-a94a-7c58c58f1d66"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", type=Path, help="12.5 m EPSG:32645 source GeoTIFF")
    args = parser.parse_args()
    with args.dem.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with rasterio.open(args.dem) as src:
        if src.crs.to_epsg() != 32645 or src.res != (12.5, 12.5):
            raise ValueError("Expected a 12.5 m grid in WGS 84 / UTM zone 45N.")
        xs, ys = transform("EPSG:4326", src.crs, [85.29], [28.86])
        x, y = xs[0], ys[0]
        station_pixel = float(next(src.sample([(x, y)]))[0])
        bounds = (x - 8000, y - 8000, x + 8000, y + 8000)
        window = from_bounds(*bounds, src.transform)
        grid = src.read(
            1, window=window, out_shape=(1280, 1280), resampling=Resampling.bilinear, masked=True
        )
        row = dict(
            source_page=SOURCE_PAGE,
            source_grid_sha256=digest,
            epsg=32645,
            pixel_m=12.5,
            extent_m=16000,
            cols=1280,
            rows=1280,
            valid_pixels=grid.count(),
            min_m=float(grid.min()),
            max_m=float(grid.max()),
            station_lon=85.29,
            station_lat=28.86,
            dem_at_rounded_position_m=station_pixel,
        )
    print(row)
    if digest != SOURCE_SHA:
        print(
            "The supplied grid differs from the local standardised source. "
            "The estimates above are a comparison only. The saved CSV was not changed."
        )
        return
    assert grid.count() == 1280**2 and (grid.min(), grid.max()) == (3963, 5205)
    assert station_pixel == 4097
    out = Path(__file__).resolve().with_name("local_terrain.csv")
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
