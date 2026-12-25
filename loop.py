"""
loop.py — the pieces of the animated futurecast, drawn by the browser.

A static map is a finished picture. The loop is the opposite: the server hands
over ingredients and the viewer's graphics card does the drawing, sixty times a
second, blending between forecast times so the weather moves instead of
stepping. Three kinds of ingredient, all in one region's map frame (the same
frame the static maps use, so everything registers):

  base   the land, water and shaded terrain, as a picture         (once a region)
  top    roads, borders, counties and place names, transparent    (once a region)
  frame  the weather at one forecast time, as data in a PNG:
         radar: red = rain, green = wintry mix, blue = snow, each the echo
         strength (0..75 dBZ on 0..255) where that type owns the spot;
         temperature and gusts: one number in red, on the kind's own
         scale (KINDS)                                           (one per time)

  flow   how the weather moves between one time and the next, as a
         small field of displacements                            (one per pair)

Frames are small (about 960 x 500), smoothed here, and coloured by the shader,
so the palette and the blend can change without redrawing anything.

The flow is what makes it a loop rather than a slideshow. Fading from one time
to the next makes every band dim where it was and brighten where it will be,
which reads as twinkling. With the flow, the shader slides the earlier picture
forward and the later one back along the motion and blends those, so a band
travels.
"""

import io
import math
import os
from datetime import datetime, timezone, timedelta

import time

import numpy as np

import hrrr_render as hr

REV = "L1"


def dims(region):
    """
    (base width, base height, frame width, frame height) in pixels. Landscape:
    the map area of a 1920 x 1080 video, under its title strip. A region asked
    for as 'name@tall' is framed upright and fills the whole 1080 x 1920 reel.
    Data frames are half the base size.
    """
    if hr.region_parts(region)[1]:
        return hr.TALL_W, hr.TALL_H, hr.TALL_W // 2, hr.TALL_H // 2
    return 1920, 1005, 960, 502


def _tag(region):
    return hr.TALL_TAG if hr.region_parts(region)[1] else ""


# model -> minutes between frames, and how far the loop runs. HRRR posts
# 15-minute fields in its sub-hourly files, which is what makes its loop smooth;
# the others are blended across their own, longer steps.
LOOPS = {
    # HRRR: its 00, 06, 12 and 18Z runs go on to 48 hours, but the 15-minute
    # files stop at 18, so the rest of a long run is hourly (long=(to, step))
    "hrrr":  dict(step=15,  to=18 * 60,  long=(48 * 60, 60), label="HRRR, next 18 to 48 hours"),
    # RRFS: only its 00, 06, 12 and 18Z runs reach 60 hours (cycle: hours between them)
    "rrfs":  dict(step=60,  to=60 * 60,  cycle=6, label="RRFS 3 km, next 60 hours"),
    # GFS: hourly files to 120 h, then only every 3 h to 384 h (late=(from, step))
    "gfs":   dict(step=60,  to=384 * 60, late=(120 * 60, 180), label="GFS, next 16 days"),
    "ecmwf": dict(step=180, to=120 * 60, label="ECMWF, next 5 days"),
    "hrdps": dict(step=60,  to=48 * 60,  label="HRDPS (Canada), next 48 hours"),
}


# What the loop can show. Radar is three numbers a pixel (rain, mix, snow) and
# travels along its own motion. The others are one number, coded into red
# between lo and hi, and blended in place: temperature and wind change where
# they are as much as they move, and a smooth field cross-fades without the
# twinkle a field of separate echoes gets. `stops` is the colour scale the
# shader reads (value, colour); `clear` fades the bottom of the scale out so
# calm air does not tint the whole map; `ticks` are the numbers on the legend.
KINDS = {
    "radar": dict(label="Radar", title="Futurecast radar"),
    "temp": dict(label="Temperature", title="Futurecast temperature", field="t2m", unit="°F",
                 lo=-30.0, hi=120.0, alpha=0.62, clear=None,
                 ticks=[-20, 0, 20, 32, 50, 70, 90, 110],
                 stops=[(-30, "#f1defa"), (-15, "#c39be0"), (0, "#8763c7"), (10, "#4f63c9"),
                        (20, "#3f8fde"), (31, "#9fd6f2"), (33, "#bfe5a6"), (42, "#79c66b"),
                        (52, "#c3dc56"), (62, "#f3d64a"), (72, "#f6a83e"), (82, "#ec6a35"),
                        (92, "#cf2f33"), (102, "#9a1640"), (120, "#5a0d3c")]),
    "gust": dict(label="Wind gusts", title="Futurecast wind gusts", field="gust", unit="mph",
                 lo=0.0, hi=127.5, alpha=0.82, clear=(12.0, 24.0),
                 ticks=[20, 30, 40, 50, 60, 70, 80, 100],
                 stops=[(0, "#d6ecf5"), (15, "#d6ecf5"), (25, "#8fcbe9"), (35, "#4d9ad6"),
                        (45, "#5a6bc8"), (55, "#8b4fbe"), (65, "#c23ea0"), (75, "#e8457a"),
                        (90, "#f68a4b"), (110, "#fde07a"), (127.5, "#fff6c9")]),
    # Clouds as a satellite sees them: clear sky is no paint, so the ground
    # shows as itself; thin cover is a faint grey veil and overcast is white,
    # with a soft shadow cast down and to the right (`shadow`). HRRR's 15-minute
    # files carry no cloud cover, so this kind steps hourly (`hourly`). No
    # numbers at the cities (`numbers`): the picture says it.
    "cloud": dict(label="Cloud cover", title="Futurecast clouds", field="tcdc", unit="%",
                  lo=0.0, hi=100.0, alpha=0.96, clear=(10.0, 92.0), shadow=0.30,
                  hourly=True, numbers=False, edge=20, ticks=[0, 25, 50, 75, 100],
                  stops=[(0, "#9aa5b1"), (40, "#c9d0d8"), (75, "#eef1f4"), (100, "#ffffff")]),
    # The lake effect score (lake_effect.py), drawn like radar: three numbers a
    # pixel, the score for what would fall as rain, a mix and snow, coloured by
    # whichever is strongest (`typed`). A score is no echo that travels, so it
    # blends in place, and it is worked out from hourly files (`hourly`).
    # Numbers at the cities only where there is a score to speak of.
    # How far the 2 m temperature is from normal for the day and hour
    # (hr.t2m_normal: ERA5 1990-2019). Red is warmer than normal, blue colder,
    # near normal is left almost clear. Where there is no normal (off North
    # America) it reads as none (`fill`).
    "anom": dict(label="Temperature vs normal", title="Temperature vs normal", field="t2m_anom", unit="°F",
                 lo=-40.0, hi=40.0, alpha=0.72, clear=None, fill=0.0, signed=True, edge=20,
                 ticks=[-30, -20, -10, 0, 10, 20, 30],
                 stops=[(-40, "#1b2a6b"), (-30, "#053061"), (-20, "#2166ac"), (-12, "#4393c3"), (-6, "#92c5de"),
                        (-2, "#e6eef2"), (0, "#f4f1ec"), (2, "#f6e6dc"), (6, "#f4a582"), (12, "#d6604d"),
                        (20, "#b2182b"), (30, "#67001f"), (40, "#3d0013")]),
    # Snowfall adding up since the run began: the model's own accumulated snow
    # where it has one, 10:1 snow where it does not (`field` lists both, first
    # that the model carries wins). A total, so hourly files (`hourly`), nothing
    # at the start, and it blends in place. Coded as its square root (`root`),
    # which keeps the first half inch readable in eight bits and still reaches
    # four feet. City numbers to a tenth of an inch (`places`).
    "snow": dict(label="Snow accumulation", title="Snowfall so far", field=("asnow", "snow10"), unit="in",
                 lo=0.0, hi=48.0, alpha=0.9, clear=(0.05, 0.4), hourly=True, root=True, places=1,
                 ticks=[1, 3, 6, 12, 18, 24, 36],
                 stops=[(0, hr.SNOW_COLORS[0])] + [(lv, c) for lv, c in zip(hr.SNOW_LEVELS[1:], hr.SNOW_COLORS[1:])]),
    "lake": dict(label="Lake effect", title="Lake effect potential", field="lake_effect", unit="of 100",
                 lo=0.0, hi=100.0, clear=(15.0, 15.0), hourly=True,
                 typed=dict(colors=hr.LAKE_COLORS, levels=hr.LAKE_LEVELS, span=hr.LAKE_TYPED["span"])),
}


def _kind(kind):
    if kind not in KINDS:
        raise ValueError("the loop shows %s" % ", ".join(KINDS))
    return kind


def _path(*parts):
    return os.path.join(hr.CACHE_DIR, "loop_%s_%s.png" % (REV, "_".join(str(p) for p in parts)))


# ------------------------------------------------------------------- runs ---
def latest_run(model):
    """
    The newest run whose whole loop is posted. HRRR's ordinary "latest run"
    counts from hour 0, so for the loop it is walked back until the last
    sub-hourly file is there too.
    """
    run = hr.latest_available_run(model)
    if LOOPS[model].get("cycle"):
        # the loop outruns the model's ordinary runs: the newest long one that
        # has posted the loop's last hour
        r, end = hr.long_run(model, run), LOOPS[model]["to"] // 60
        for _ in range(3):
            if hr._exists(hr._index_url(hr._grib_url(model, "sfc", r, end))):
                break
            r -= timedelta(hours=LOOPS[model]["cycle"])
        return r
    if model != "hrrr":
        return run
    for back in range(0, 5):
        r = run - timedelta(hours=back)
        if hr._exists(hr._index_url(hr._grib_url("hrrr", "subh", r, 18))):
            return r
    return run - timedelta(hours=1)


def step(model, kind="radar"):
    """Minutes between frames: the model's own, or hourly for a kind its sub-hourly files lack."""
    return max(LOOPS[model]["step"], 60 if KINDS[kind].get("hourly") else 0)


def field_of(model, kind):
    """The field a kind shows on one model: the first of its choices the model carries."""
    names = KINDS[kind]["field"]
    names = (names,) if isinstance(names, str) else names
    for n in names[:-1]:
        try:
            hr.spec(n, model)
            return n
        except ValueError:
            pass
    return names[-1]


_LONG = {}              # (model, run) -> when its last hour was last looked for, or True once seen


def goes_long(model, run_dt):
    """
    True if this run's loop carries on past the model's ordinary length: a run
    that goes the long way (HRRR's 00, 06, 12 and 18Z) whose last hour is
    posted. Asked of AWS at most once every few minutes until it is there.
    """
    lg = LOOPS[model].get("long")
    if not lg or run_dt is None or run_dt.hour not in hr.MODELS[model].get("long", ((),))[0]:
        return False
    key = (model, run_dt.strftime("%Y%m%d%H"))
    seen = _LONG.get(key)
    if seen is True:
        return True
    if seen and time.time() - seen < 300:
        return False
    if hr._exists(hr._index_url(hr._grib_url(model, "sfc", run_dt, lg[0] // 60))):
        _LONG[key] = True
        return True
    _LONG[key] = time.time()
    return False


def minutes(model, kind="radar", run=None):
    """
    Every frame time: at the model's step, and at its later step past `late`,
    if it has one. Given a run that goes the long way, its hours past the
    ordinary end as well (`long`).
    """
    to, s = LOOPS[model]["to"], step(model, kind)
    late = LOOPS[model].get("late")
    if late:
        cut, ls = late
        return list(range(0, min(cut, to) + 1, s)) + list(range(cut + ls, to + 1, max(ls, s)))
    out = list(range(0, to + 1, s))
    if goes_long(model, run):
        end, ls = LOOPS[model]["long"]
        out += list(range(to + max(ls, s), end + 1, max(ls, s)))
    return out


def next_minute(model, m, kind="radar", run=None):
    """The frame time after m, or None if m is the last one or not a frame time."""
    ms = minutes(model, kind, run)
    i = ms.index(m) if m in ms else -1
    return ms[i + 1] if 0 <= i < len(ms) - 1 else None


def prev_minute(model, m, kind="radar", run=None):
    """The frame time before m, or None."""
    ms = minutes(model, kind, run)
    i = ms.index(m) if m in ms else -1
    return ms[i - 1] if i > 0 else None


# ----------------------------------------------------------------- weather ---
def _fields(model, run_dt, m):
    """(dbz, kind, t2m, lat, lon) on the model grid at m minutes into the run."""
    if model == "hrrr" and m <= LOOPS["hrrr"]["to"]:
        url = hr._grib_url("hrrr", "subh", run_dt, int(math.ceil(m / 60.0)))
        when = "anl:" if m == 0 else "%d min fcst:" % m
        one = lambda var: hr._one(model, url, ":%s:%s" % (var, when))
        arrs, lat, lon = one("REFC:entire atmosphere")
        dbz = arrs[0]
        kind = np.zeros_like(dbz)
        for code, var in enumerate(("CRAIN", "CFRZR", "CICEP", "CSNOW"), start=1):
            kind = np.where(one(var + ":surface")[0][0] > 0.5, float(code), kind)
        t2m = one("TMP:2 m above ground")[0][0]
        return dbz, kind, t2m, lat, lon
    fxx = m // 60
    url = hr._grib_url(model, "sfc", run_dt, fxx)
    if model in hr.RATE_RADAR:
        rate = hr._one(model, url, hr.spec("prate", model)["search"])[0][0] * 3600.0
        dbz = 10.0 * np.log10(200.0 * np.maximum(rate, 1e-4) ** 1.6)
    else:
        dbz = hr._one(model, url, ":REFC:")[0][0]
    kind, lat, lon = hr._fetch(hr.spec("ptype", model), model, run_dt, fxx)
    t2m = hr._one(model, url, hr.spec("t2m", model)["search"])[0][0]
    return dbz, kind, t2m, lat, lon


def _scalar(model, run_dt, m, kind):
    """(values in the kind's units, lat, lon) at m minutes into the run."""
    k = KINDS[kind]
    f = hr.spec(field_of(model, kind), model)
    if f["min_fxx"] and m // 60 < f["min_fxx"]:
        # a total has nothing in it yet at the start of the run
        data, lat, lon = hr._fetch(f, model, run_dt, f["min_fxx"])
        return np.zeros_like(data), lat, lon
    if f.get("anom"):
        # the temperature the usual way (HRRR's 15-minute files included), less the normal then
        t = hr.spec("t2m", model)
        if model == "hrrr" and m <= LOOPS["hrrr"]["to"]:
            url = hr._grib_url("hrrr", "subh", run_dt, int(math.ceil(m / 60.0)))
            arrs, lat, lon = hr._one(model, url, t["search"].rstrip(":") + ":" + ("anl:" if m == 0 else "%d min fcst:" % m))
            data = arrs[0]
        else:
            data, lat, lon = hr._fetch(t, model, run_dt, m // 60)
        return (data - hr.t2m_normal(run_dt + timedelta(minutes=m), lat, lon)) * 1.8, lat, lon
    if model == "hrrr" and not k.get("hourly") and m <= LOOPS["hrrr"]["to"]:
        url = hr._grib_url("hrrr", "subh", run_dt, int(math.ceil(m / 60.0)))
        when = "anl:" if m == 0 else "%d min fcst:" % m
        arrs, lat, lon = hr._one(model, url, f["search"].rstrip(":") + ":" + when)
        data = arrs[0]
    else:
        try:
            data, lat, lon = hr._fetch(f, model, run_dt, m // 60)
        except Exception:
            # A gust is the strongest since the last output, so some models
            # have none at the very start: the wind there will do.
            if kind != "gust" or m:
                raise
            f = hr.spec("wind10m", model)
            data, lat, lon = hr._fetch(f, model, run_dt, 0)
    return f["conv"](data) if f.get("conv") else data, lat, lon


# ---------------------------------------------------------------- regrid ---
_INDEX = {}             # (model, region) -> (i, j) fractional grid indices per frame pixel


@hr._locked
def _index(model, region, lat, lon):
    """
    Where each pixel of the frame falls on the model's grid, as fractional row
    and column, so a field becomes a picture with one bilinear lookup. Worked
    out once per model and region: the grid is regular in its own projection
    (Lambert for HRRR and RRFS, plain latitude and longitude for GFS and ECMWF,
    latitude and longitude about a moved pole for the HRDPS), so its spacing is
    measured from the grid itself, not assumed.
    """
    key = (model, region)
    if key in _INDEX:
        return _INDEX[key]
    import cartopy.crs as ccrs
    proj, x0, x1, y0, y1 = hr.frame(region)
    _, _, FRAME_W, FRAME_H = dims(region)
    xs = x0 + (np.arange(FRAME_W) + 0.5) * (x1 - x0) / FRAME_W
    ys = y1 - (np.arange(FRAME_H) + 0.5) * (y1 - y0) / FRAME_H
    X, Y = np.meshgrid(xs, ys)
    pc = ccrs.PlateCarree()
    ll = pc.transform_points(proj, X, Y)
    plon, plat = ll[..., 0], ll[..., 1]
    if model in ("gfs", "ecmwf"):
        i = (plat - lat[0, 0]) / (lat[-1, 0] - lat[0, 0]) * (lat.shape[0] - 1)
        j = (plon - lon[0, 0]) / (lon[0, -1] - lon[0, 0]) * (lon.shape[1] - 1)
    else:
        if model in hr.GRID_POLE:
            # GRIB names the south pole of the rotation; cartopy wants the north
            slat, slon = hr.GRID_POLE[model]
            grid = ccrs.RotatedPole(pole_longitude=(slon + 180.0) % 360.0, pole_latitude=-slat)
        else:
            grid = ccrs.LambertConformal(
                central_longitude=-97.5, central_latitude=38.5, standard_parallels=(38.5, 38.5),
                globe=ccrs.Globe(semimajor_axis=6371229, semiminor_axis=6371229))
        corner = grid.transform_points(pc, np.array([lon[0, 0], lon[0, -1], lon[-1, 0]], dtype="float64"),
                                       np.array([lat[0, 0], lat[0, -1], lat[-1, 0]], dtype="float64"))
        dx = (corner[1, 0] - corner[0, 0]) / (lon.shape[1] - 1)
        dy = (corner[2, 1] - corner[0, 1]) / (lat.shape[0] - 1)
        g = grid.transform_points(pc, plon, plat)
        i, j = (g[..., 1] - corner[0, 1]) / dy, (g[..., 0] - corner[0, 0]) / dx
    _INDEX[key] = (i.astype("float32"), j.astype("float32"))
    return _INDEX[key]


def _sample(a, i, j):
    """Bilinear lookup of grid `a` at fractional (i, j); zero off the grid."""
    n, m = a.shape
    ok = (i >= 0) & (i <= n - 1) & (j >= 0) & (j <= m - 1)
    i0 = np.clip(np.floor(i).astype(int), 0, n - 2)
    j0 = np.clip(np.floor(j).astype(int), 0, m - 2)
    fi, fj = np.clip(i - i0, 0, 1), np.clip(j - j0, 0, 1)
    out = (a[i0, j0] * (1 - fi) * (1 - fj) + a[i0 + 1, j0] * fi * (1 - fj)
           + a[i0, j0 + 1] * (1 - fi) * fj + a[i0 + 1, j0 + 1] * fi * fj)
    return np.where(ok, out, 0.0)


def frames(model, run_dt, m, regions, flows=True, kind="radar"):
    """
    Draw the data frame at m minutes for each region, skipping any on disk.
    One call per time covers every region, because the six downloads behind a
    frame are the cost and they are the same for all of them.
    """
    todo = [r for r in regions if not os.path.exists(frame_path(model, run_dt, m, r, kind))]
    if KINDS[kind].get("typed"):
        if todo:
            _typed_frames(model, run_dt, m, todo, kind)
        return
    if kind != "radar":
        if todo:
            _scalar_frames(model, run_dt, m, todo, kind)
        return
    if not todo:
        return _pair_up(model, run_dt, m, regions) if flows else None
    from PIL import Image
    dbz, kind, t2m, lat, lon = _fields(model, run_dt, m)
    dbz = np.where(np.isfinite(dbz), np.clip(dbz, 0, 75), 0.0)
    dbz = np.where(dbz >= 5, dbz, 0.0)
    group = np.where(kind == 4, 2, np.where((kind == 2) | (kind == 3), 1, 0))
    group = np.where((kind == 0) & (t2m < 273.65), 2, group)
    chans = [np.where(group == g, dbz, 0.0).astype("float32") for g in range(3)]
    for region in todo:
        i, j = _index(model, region, lat, lon)
        # Coarse grids are stretched a long way to fill a frame; smoothing after
        # the stretch rounds off the facets a bilinear lookup leaves behind.
        cell = abs(float(i[0, 0] - i[-1, 0])) / i.shape[0]        # grid cells per pixel
        passes = 2 if cell > 0.5 else int(min(10, round(1.5 / max(cell, 0.05))))
        rgb = np.stack([hr._smooth(_sample(c, i, j), passes) for c in chans], axis=-1)
        img = Image.fromarray(np.clip(rgb / 75.0 * 255.0, 0, 255).astype("uint8"), "RGB")
        path = frame_path(model, run_dt, m, region)
        tmp = hr.part_name(path)
        img.save(tmp, format="PNG", optimize=True)
        os.replace(tmp, path)
    if flows:
        _pair_up(model, run_dt, m, regions)


def _typed_frames(model, run_dt, m, regions, kind):
    """A score that comes as group * 100 + score, split into a channel per group like radar."""
    from PIL import Image
    k = KINDS[kind]
    data, lat, lon = hr._fetch(hr.spec(k["field"], model), model, run_dt, m // 60)
    ok = np.isfinite(data)
    group, score = np.where(ok, data // 100, -1), np.where(ok, data % 100, 0.0)
    chans = [np.where(group == g, score, 0.0).astype("float32") for g in range(3)]
    for region in regions:
        i, j = _index(model, region, lat, lon)
        cell = abs(float(i[0, 0] - i[-1, 0])) / i.shape[0]
        passes = 2 if cell > 0.5 else int(min(10, round(1.5 / max(cell, 0.05))))
        rgb = np.stack([hr._smooth(_sample(c, i, j), passes) for c in chans], axis=-1)
        img = Image.fromarray(np.clip(rgb / k["hi"] * 255.0, 0, 255).astype("uint8"), "RGB")
        path = frame_path(model, run_dt, m, region, kind)
        tmp = hr.part_name(path)
        img.save(tmp, format="PNG", optimize=True)
        os.replace(tmp, path)


def _scalar_frames(model, run_dt, m, regions, kind):
    from PIL import Image
    k = KINDS[kind]
    data, lat, lon = _scalar(model, run_dt, m, kind)
    data = np.where(np.isfinite(data), data, k.get("fill", k["lo"])).astype("float32")
    for region in regions:
        i, j = _index(model, region, lat, lon)
        cell = abs(float(i[0, 0] - i[-1, 0])) / i.shape[0]
        passes = 2 if cell > 0.5 else int(min(10, round(1.5 / max(cell, 0.05))))
        # off the grid reads as the bottom of the scale (clear, for gusts)
        ok = (i >= 0) & (i <= lat.shape[0] - 1) & (j >= 0) & (j <= lat.shape[1] - 1)
        v = np.where(ok, _sample(data, i, j), k.get("fill", k["lo"]))
        if k.get("edge"):
            # feathered out over the last `edge` grid cells, so cloud does not
            # stop on a hard line where the model's grid ends
            n, mm = lat.shape
            near = np.minimum(np.minimum(i, n - 1 - i), np.minimum(j, mm - 1 - j))
            base = k.get("fill", k["lo"])
            v = base + (v - base) * np.clip(near / k["edge"], 0.0, 1.0)
        v = hr._smooth(v, passes)
        part = np.clip((v - k["lo"]) / (k["hi"] - k["lo"]), 0.0, 1.0)
        r = np.round((np.sqrt(part) if k.get("root") else part) * 255.0).astype("uint8")
        rgb = np.zeros(r.shape + (3,), dtype="uint8")
        rgb[..., 0] = r
        path = frame_path(model, run_dt, m, region, kind)
        tmp = hr.part_name(path)
        Image.fromarray(rgb, "RGB").save(tmp, format="PNG", optimize=True)
        os.replace(tmp, path)


def _pair_up(model, run_dt, m, regions):
    """Work out the flow to and from a frame's neighbours wherever both ends exist."""
    for region in regions:
        for a in (prev_minute(model, m, run=run_dt), m):
            b = next_minute(model, a, run=run_dt) if a is not None else None
            if b is not None \
                    and os.path.exists(frame_path(model, run_dt, a, region)) \
                    and os.path.exists(frame_path(model, run_dt, b, region)) \
                    and not os.path.exists(flow_path(model, run_dt, a, region)):
                try:
                    flow_png(model, run_dt, a, region)
                except Exception:
                    pass


# ------------------------------------------------------------------- flow ---
FLOW_REV = "F2"
_DS, _WIN, _STRIDE = 4, 5, 4        # work at 1/4 size; 11 x 11 windows every 4th cell


@hr._locked
def flow_scale(model, region, gap=None):
    """
    The largest displacement, in frame pixels, the flow of this model and
    region can express: weather moving 40 m/s for one step, capped where the
    search would stop being a search. Without `gap` it is for the model's
    longest step, which is the scale every flow PNG of the model is coded in;
    with `gap` (minutes between two frames) it is how far to search that pair.
    """
    _, x0, x1, _, _ = hr.frame(region)
    px = (x1 - x0) / dims(region)[2]                          # metres per frame pixel
    lg = LOOPS[model].get("long")
    if gap is None or not lg:
        gap = max(LOOPS[model]["step"], lg[1] if lg else 0)
    return float(min(96.0, max(8.0, 40.0 * gap * 60.0 / px)))


def _boxsum(a, r):
    """Sum over the (2r+1) square window round every cell, edges padded."""
    p = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").cumsum(0).cumsum(1)
    k = 2 * r + 1
    return p[k:, k:] - p[:-k, k:] - p[k:, :-k] + p[:-k, :-k]


def _flow(a, b, maxd):
    """
    Displacement field carrying picture `a` onto picture `b`, by block matching:
    for each window, the shift of `b` that best matches `a`, with a small price
    on distance so featureless ground does not wander. Windows holding no
    weather take their motion from neighbours that do. Returns (rows, cols, 2)
    as (dx, dy) in full-frame pixels.
    """
    h, w = (a.shape[0] // _DS) * _DS, (a.shape[1] // _DS) * _DS
    A = a[:h, :w].reshape(h // _DS, _DS, w // _DS, _DS).mean((1, 3))
    B = b[:h, :w].reshape(h // _DS, _DS, w // _DS, _DS).mean((1, 3))
    R = int(math.ceil(maxd / _DS))
    Bp = np.pad(B, R, mode="constant")
    gy, gx = np.arange(_STRIDE // 2, A.shape[0], _STRIDE), np.arange(_STRIDE // 2, A.shape[1], _STRIDE)
    best = np.full((gy.size, gx.size), np.inf, dtype="float32")
    dxy = np.zeros((gy.size, gx.size, 2), dtype="float32")
    area = float((2 * _WIN + 1) ** 2)
    for sy in range(-R, R + 1):
        for sx in range(-R, R + 1):
            shifted = Bp[R + sy:R + sy + A.shape[0], R + sx:R + sx + A.shape[1]]
            cost = _boxsum(np.abs(A - shifted), _WIN)[np.ix_(gy, gx)] / area + 0.0015 * math.hypot(sx, sy)
            if sx == 0 and sy == 0:
                still = cost
            better = cost < best
            best = np.where(better, cost, best)
            dxy[better] = (sx, sy)
    # a shift has to earn its place: where moving the window barely beats
    # leaving it alone, the weather there is changing, not travelling
    dxy[best > 0.8 * still] = 0.0
    # Trust a window by how much weather is in it, then let motion spread into
    # the empty ones. Double precision: the running sums behind _boxsum leave
    # float32 residue where the true sum is zero, and dividing by that residue
    # once produced displacements of millions of pixels.
    weight = (_boxsum(A + B, _WIN)[np.ix_(gy, gx)] / area > 0.02).astype("float64")
    dxy = dxy.astype("float64")
    for _ in range(6):
        wsum = _boxsum(weight, 1)
        known = wsum > 1e-3
        dxy = np.stack([np.where(known, _boxsum(dxy[..., k] * weight, 1) / np.where(known, wsum, 1.0), 0.0)
                        for k in (0, 1)], axis=-1)
        weight = np.where(known, np.minimum(1.0, wsum / 9.0 + weight * 0.5), 0.0)
    return np.clip(dxy * _DS, -maxd, maxd).astype("float32")


def flow_path(model, run_dt, m, region):
    return os.path.join(hr.CACHE_DIR, "loop_%s_flow_%s_%s_%04d_%s.png" % (
        FLOW_REV, model, run_dt.strftime("%Y%m%d%H"), m, region + _tag(region)))


def flow_png(model, run_dt, m, region):
    """The flow from the frame at m minutes to the next one. Makes both if need be."""
    nxt = next_minute(model, m, run=run_dt)
    if nxt is None:
        raise ValueError("no pair of frames starts at %d minutes" % m)
    path = flow_path(model, run_dt, m, region)
    if os.path.exists(path):
        return path
    from PIL import Image
    frames(model, run_dt, m, [region], flows=False)
    frames(model, run_dt, nxt, [region], flows=False)
    load = lambda mm: np.asarray(Image.open(frame_path(model, run_dt, mm, region)), dtype="float32").max(-1) / 255.0
    maxd = flow_scale(model, region)
    d = np.clip(_flow(load(m), load(nxt), flow_scale(model, region, nxt - m)) / maxd, -1, 1)
    rgb = np.zeros(d.shape[:2] + (3,), dtype="uint8")
    rgb[..., :2] = np.round(128 + d * 127).astype("uint8")
    tmp = hr.part_name(path)
    Image.fromarray(rgb, "RGB").save(tmp, format="PNG")
    os.replace(tmp, path)
    return path


def frame_path(model, run_dt, m, region, kind="radar"):
    # radar frames keep the names they had before there were other kinds
    return _path(model, run_dt.strftime("%Y%m%d%H"), "%04d" % m, region + _tag(region)
                 + ("" if kind == "radar" else "_" + kind))


def frame_png(model, run_dt, m, region, kind="radar"):
    _kind(kind)
    if m not in minutes(model, kind, run_dt):
        raise ValueError("%s frames are every %d minutes out to %d hours" % (
            hr.MODELS[model]["label"], step(model, kind), LOOPS[model]["to"] // 60))
    frames(model, run_dt, m, [region], kind=kind)
    return frame_path(model, run_dt, m, region, kind)


# ------------------------------------------------------------ base layers ---
@hr._locked
def base_png(region, layer):
    """
    'base': land, water and shaded terrain. 'top': roads, borders, counties and
    place names on a transparent sheet. The weather goes between the two.
    """
    if layer not in ("base", "top"):
        raise ValueError("layer is base or top")
    name, _ = hr.region_parts(region)
    BASE_W, BASE_H, _, _ = dims(region)
    path = os.path.join(hr.CACHE_DIR, "geo", "loop_%s_%s_%s_%s.png" % (
        layer, region + _tag(region), REV, hr.BASE_REV))
    if os.path.exists(path):
        return path
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    import relief
    proj, x0, x1, y0, y1 = hr.frame(region)
    w, e, _, _ = hr.REGIONS[name]["box"]
    regional, close = (e - w) < 22, (e - w) < 10
    dpi = 100
    fig = plt.figure(figsize=(BASE_W / dpi, BASE_H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1], projection=proj)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    base = hr._basemap(region, proj, x0, x1, y0, y1)

    def put(name, **kw):
        if base[name]:
            ax.add_geometries(base[name], crs=proj, **kw)

    if layer == "base":
        ax.set_facecolor(hr.WATER)
        ax.patch.set_visible(True)
        put("land", facecolor=hr.LAND, edgecolor="none", zorder=1)
        put("lakes", facecolor=hr.WATER, edgecolor="none", zorder=1)
        try:
            shade = relief.shade(region + _tag(region), proj, x0, x1, y0, y1, BASE_W, BASE_H, hr.CACHE_DIR)
            ax.imshow(relief.overlay(shade, 0.50, 0.75), extent=(x0, x1, y0, y1), origin="upper",
                      interpolation="nearest", zorder=1.5)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
        except Exception:
            pass
    else:
        line = hr.INK
        put("roads", facecolor="none", edgecolor="#5a4632", linewidth=1.0 if close else 0.65,
            alpha=0.5 if close else 0.4, zorder=2.8)
        put("lakes", facecolor="none", edgecolor=line, linewidth=0.65, zorder=3)
        put("coast", facecolor="none", edgecolor=line, linewidth=0.8, zorder=3)
        put("states", facecolor="none", edgecolor=line, linewidth=0.75, zorder=3)
        put("borders", facecolor="none", edgecolor=line, linewidth=1.2, zorder=3)
        put("counties", facecolor="none", edgecolor=line, linewidth=0.4, alpha=0.32, zorder=3)
        halo = [pe.withStroke(linewidth=3.2, foreground="white")]
        cities = hr.city_labels(region, limit=18)
        for name, cx, cy, major in cities:
            ax.plot(cx, cy, "o", ms=5.6 if major else 4.0, color="#111", mec="white", mew=1.0, zorder=5)
            ax.text(cx, cy - (y1 - y0) * 0.013, name, ha="center", va="top",
                    fontsize=16 if major else 12.5, fontweight="semibold" if major else "medium",
                    color="#111" if major else "#2b2b2b", path_effects=halo, zorder=6)
        for name, cx, cy in hr.water_labels(region, cities):
            ax.text(cx, cy, name.upper(), ha="center", va="center", fontsize=12.5, fontweight="medium",
                    color="#4f7391", alpha=0.9, zorder=4,
                    path_effects=[pe.withStroke(linewidth=2.8, foreground="white", alpha=0.7)])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = hr.part_name(path)
    fig.savefig(tmp, format="png", dpi=dpi, transparent=(layer == "top"),
                facecolor=hr.WATER if layer == "base" else "none")
    plt.close(fig)
    os.replace(tmp, path)
    return path


# ------------------------------------------------------------------- meta ---
def recent_runs(model, region, have, count=None, kind="radar"):
    """
    The newest run whose whole loop is posted and the ones before it, newest
    first, each with how many of its frames are drawn for this region: what the
    page's run picker lists.
    """
    cycle = LOOPS[model].get("cycle") or hr.MODELS[model]["cycle"]
    count = count or {1: 10, 6: 5, 12: 4}.get(cycle, 5)
    latest = latest_run(model)
    out = []
    for k in range(count):
        r = latest - timedelta(hours=k * cycle)
        mins = minutes(model, kind, r)
        out.append(dict(run=r.strftime("%Y%m%d%H"), iso=r.strftime("%Y-%m-%dT%H:00:00Z"),
                        ready=sum(os.path.basename(frame_path(model, r, m, region, kind)) in have for m in mins),
                        of=len(mins), hours=mins[-1] // 60))
    return out


@hr._locked
def spots(region, where):
    """Where each (lat, lon) falls in a region's frame, as fractions across and down, or None if outside it."""
    import cartopy.crs as ccrs
    proj, x0, x1, y0, y1 = hr.frame(region)
    out = []
    for lat, lon in where:
        x, y = proj.transform_point(lon, lat, ccrs.PlateCarree())
        fx, fy = (x - x0) / (x1 - x0), (y1 - y) / (y1 - y0)
        out.append(dict(x=float(fx), y=float(fy)) if 0 <= fx <= 1 and 0 <= fy <= 1 else None)
    return out


@hr._locked
def places(region, spots):
    """The town at each (x, y) spot of a region's frame (fractions across and down), or None."""
    import cartopy.crs as ccrs
    proj, x0, x1, y0, y1 = hr.frame(region)
    out = []
    for fx, fy in spots:
        lon, lat = ccrs.PlateCarree().transform_point(x0 + fx * (x1 - x0), y1 - fy * (y1 - y0), proj)
        out.append(hr.place_near(float(lat), float(lon)))
    return out


def cities(region):
    """The places on the label sheet, as fractions across and down the map."""
    proj, x0, x1, y0, y1 = hr.frame(region)
    out = [dict(name=n, x=(cx - x0) / (x1 - x0), y=(y1 - cy) / (y1 - y0), major=bool(major))
           for n, cx, cy, major in hr.city_labels(region, limit=18)]
    # Buffalo's neighborhoods (buffalo_hoods.json, verify/build_hoods.py), where
    # the frame is fine enough to tell them apart: the snow loop gives the city
    # the most any of them gets and names it, not the one point downtown.
    if (x1 - x0) / dims(region)[2] <= 1500.0:
        import json
        import cartopy.crs as ccrs
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "buffalo_hoods.json")) as fh:
            hoods = json.load(fh)
        for c in out:
            if c["name"] == hoods["city"]:
                pts = proj.transform_points(ccrs.PlateCarree(), np.array([h["lon"] for h in hoods["hoods"]]),
                                            np.array([h["lat"] for h in hoods["hoods"]]))
                c["hoods"] = [dict(name=h["name"], x=float((px - x0) / (x1 - x0)), y=float((y1 - py) / (y1 - y0)))
                              for h, (px, py, _) in zip(hoods["hoods"], pts)]
    return out


def meta(model, region, run=None, kind="radar"):
    """
    Everything the page needs to start: the run, the frame times, the layers.
    `run` (a UTC datetime) picks an earlier run; without it, the newest whose
    whole loop is posted.
    """
    if model not in LOOPS:
        raise ValueError("no loop for %r" % model)
    _kind(kind)
    name, tall = hr.region_parts(region)
    BASE_W, BASE_H, FRAME_W, FRAME_H = dims(region)
    newest = latest_run(model)
    if run is None or run > newest:
        run = newest
    if LOOPS[model].get("cycle"):
        run = hr.long_run(model, run)       # a short run asked for: the long one before it
    stamp = run.strftime("%Y%m%d%H")
    mins = minutes(model, kind, run)
    have = {n for n in os.listdir(hr.CACHE_DIR) if n.startswith("loop_")}
    k = KINDS[kind]
    if k.get("field"):
        hr.spec(field_of(model, kind), model)   # ValueError if this model does not carry it
    typed = k.get("typed")
    if kind == "radar":
        scale = {}
    elif typed:
        scale = dict(unit=k["unit"], lo=k["lo"], hi=k["hi"], clear=k["clear"], cities=cities(region))
    else:
        scale = dict(
            unit=k["unit"], lo=k["lo"], hi=k["hi"], alpha=k["alpha"], clear=k["clear"],
            ticks=k["ticks"], stops=k["stops"], shadow=k.get("shadow", 0.0),
            root=bool(k.get("root")), places=k.get("places", 0), signed=bool(k.get("signed")),
            cities=cities(region) if k.get("numbers", True) else None)
    # how a typed picture's colour steps run: first level, step, and the
    # value at full brightness in a frame (radar: 5 dBZ, 10 dBZ steps, 75 dBZ)
    ramp = [typed["levels"][0], typed["levels"][1] - typed["levels"][0], k["hi"]] if typed else [5, 10, 75]
    return dict(
        kind=kind, kind_label=k["label"], title=k["title"], scale=scale,
        typed=kind == "radar" or bool(typed), ramp=ramp, span=(typed or {}).get("span", "light to heavy"),
        kinds=[dict(key=key, label=v["label"]) for key, v in KINDS.items()],
        model=model, name=hr.MODELS[model]["name"], credit=hr.credit(model),
        region=region, tall=tall, region_label=hr.REGIONS[name]["label"], tz=hr.REGIONS[name]["tz"],
        run=stamp, run_iso=run.strftime("%Y-%m-%dT%H:00:00Z"),
        latest_run=newest.strftime("%Y%m%d%H"), runs=recent_runs(model, region, have, kind=kind),
        step=step(model, kind), minutes=mins, usual=LOOPS[model]["to"],
        ready=[m for m in mins if os.path.basename(frame_path(model, run, m, region, kind)) in have],
        width=BASE_W, height=BASE_H, frame_w=FRAME_W, frame_h=FRAME_H,
        flow_scale=flow_scale(model, region), cities=cities(region),
        models=[dict(key=k, label=v["label"]) for k, v in LOOPS.items()],
        regions=hr.region_catalog(),
        colors=(typed or {}).get("colors", hr.RP_COLORS), levels=(typed or {}).get("levels", hr.RP_LEVELS),
        groups=hr.RP_GROUPS,
    )
