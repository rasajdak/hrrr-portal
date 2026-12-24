"""
Builds places.npz: the named towns of North America, for putting a name to a
spot on a map (the snow loop names the town each band's heaviest total is in).

Source: GeoNames cities500 (every populated place of 500 people or more),
https://download.geonames.org/export/dump/cities500.zip, CC BY 4.0. Download
and unzip it, then:

    uv run --with numpy python verify/build_places.py path/to/cities500.txt

Sections of a big city (PPLX) are left out, so a spot in Buffalo reads
"Buffalo" and not the name of a neighbourhood.
"""
import os
import sys

import numpy as np

BOX = (-145.0, -45.0, 10.0, 65.0)             # W, E, S, N: the same as t2m_normals.npz
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "places.npz")


def main(path):
    w, e, s, n = BOX
    names, lat, lon, pop = [], [], [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            c = line.rstrip("\n").split("\t")
            if c[7] == "PPLX" or c[8] not in ("US", "CA", "MX"):
                continue
            y, x = float(c[4]), float(c[5])
            if not (w <= x <= e and s <= y <= n):
                continue
            names.append(c[1]); lat.append(y); lon.append(x); pop.append(int(c[14] or 0))
    np.savez_compressed(OUT, name=np.array(names), lat=np.array(lat, "float32"),
                        lon=np.array(lon, "float32"), pop=np.array(pop, "int32"),
                        source="GeoNames cities500, CC BY 4.0")
    print(OUT, len(names), "places,", os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
