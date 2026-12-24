"""
Builds t2m_normals.npz: what the 2 m temperature normally is over North
America, for any day of the year and hour of the day. The temperature anomaly
field (hrrr_render "t2m_anom") is the forecast minus this.

Source: the ERA5 hourly climatology that WeatherBench 2 publishes in Google's
public bucket (gs://weatherbench2/datasets/era5-hourly-climatology/
1990-2019_6h_1440x721.zarr): the 1990-2019 mean 2 m temperature at 00, 06, 12
and 18Z for each day of the year, on ERA5's 0.25 degree grid. No key needed.

The whole array is 6 GB, far more than a normal needs: the seasons are smooth.
So this reads three days in every fifteen, and keeps, for each grid point and
each of the four hours, the yearly mean and the first three harmonics of the
year (seven numbers), cropped to North America. That is the file.

    uv run --with numpy --with numcodecs python verify/build_normals.py
"""
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numcodecs import Blosc

BASE = ("https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology/"
        "1990-2019_6h_1440x721.zarr/")
BOX = (-145.0, -45.0, 10.0, 65.0)             # W, E, S, N kept
EVERY = 5                                     # one day-chunk (3 days) in this many
HARMONICS = 3
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "t2m_normals.npz")


def get(name):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(BASE + name, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise


def array(name, dtype, shape):
    return np.frombuffer(Blosc().decode(get(name)), dtype=dtype).reshape(shape)


def main():
    meta = json.loads(get(".zmetadata"))["metadata"]
    za = meta["2m_temperature/.zarray"]
    assert meta["2m_temperature/.zattrs"]["_ARRAY_DIMENSIONS"] == ["hour", "dayofyear", "latitude", "longitude"]
    (nh, nd, ny, nx), (ch, cd, _, _) = za["shape"], za["chunks"]
    lat = array("latitude/0", "<f4", (ny,))
    lon = array("longitude/0", "<f4", (nx,))
    hours = array("hour/0", "<i8", (nh,))
    days = array("dayofyear/0", "<i8", (nd,))
    assert list(hours) == [0, 6, 12, 18], hours
    w, e, s, n = BOX
    rows = np.where((lat >= s) & (lat <= n))[0]
    cols = np.where((lon >= w % 360) & (lon <= e % 360))[0]
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1

    picks = list(range(0, nd // cd, EVERY))

    def chunk(key):
        hc, dc = key
        a = array("2m_temperature/%d.%d.0.0" % (hc, dc), "<f4", (ch, cd, ny, nx))
        return key, a[:, :, r0:r1, c0:c1].copy()

    keys = [(hc, dc) for dc in picks for hc in range(-(-nh // ch))]
    got = {}
    with ThreadPoolExecutor(6) as ex:
        for i, (key, a) in enumerate(ex.map(chunk, keys)):
            got[key] = a
            print("\r%d of %d chunks" % (i + 1, len(keys)), end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    used, samples = [], []                    # day of year, and (hour, lat, lon) for it
    for dc in picks:
        for k in range(cd):
            d = dc * cd + k
            if d >= nd:
                continue
            one = np.stack([got[(h // ch, dc)][h % ch, k] for h in range(nh)])
            if not np.isfinite(one).all():
                continue
            used.append(int(days[d]))
            samples.append(one)
    y = np.stack(samples)                     # (days, hour, lat, lon)
    t = 2 * np.pi * (np.array(used) - 1) / 366.0
    cols_ = [np.ones_like(t)]
    for k in range(1, HARMONICS + 1):
        cols_ += [np.cos(k * t), np.sin(k * t)]
    A = np.stack(cols_, axis=1)               # (days, 7)
    coef = np.tensordot(np.linalg.pinv(A), y, axes=(1, 0))        # (7, hour, lat, lon)
    resid = y - np.tensordot(A, coef, axes=(1, 0))
    print("%d days read; fit misses them by %.2f K rms, %.2f K at worst" % (
        len(used), float(np.sqrt((resid ** 2).mean())), float(np.abs(resid).max())))
    coef[0] -= 273.15
    packed = np.round(coef * 100.0).astype("int16")               # hundredths of a degree
    np.savez_compressed(OUT, coef=packed, lat=lat[r0:r1].astype("float32"),
                        lon=((lon[c0:c1] + 180) % 360 - 180).astype("float32"),
                        hours=hours.astype("int16"), harmonics=HARMONICS, period=366.0,
                        source="ERA5 1990-2019 hourly climatology (WeatherBench 2), 0.25 deg")
    print(OUT, os.path.getsize(OUT) // 1024, "KB", packed.shape)


if __name__ == "__main__":
    main()
