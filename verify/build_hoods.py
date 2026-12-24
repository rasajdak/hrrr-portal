"""
Builds buffalo_hoods.json: the centre of each of Buffalo's 35 planning
neighborhoods. The snow loop reads the total at each, so Buffalo's number is
the most any part of the city gets, with the neighborhood named, instead of
the one point downtown.

Source: the City of Buffalo's open data, "Neighborhoods" (layer ekfg-mtu8):
    curl -o hoods.geojson 'https://data.buffalony.gov/resource/ekfg-mtu8.geojson?$limit=200'
    python3 verify/build_hoods.py hoods.geojson
"""
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "buffalo_hoods.json")


def centre(geom):
    """Area-weighted centroid of a MultiPolygon's outer rings (lon, lat)."""
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    A = cx = cy = 0.0
    for poly in polys:
        ring = poly[0]
        for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
            a = x0 * y1 - x1 * y0
            A += a; cx += (x0 + x1) * a; cy += (y0 + y1) * a
    return cx / (3 * A), cy / (3 * A)


def main(path):
    out = []
    for f in json.load(open(path))["features"]:
        lon, lat = centre(f["geometry"])
        out.append(dict(name=f["properties"]["nbhdname"], lat=round(lat, 4), lon=round(lon, 4)))
    out.sort(key=lambda h: h["name"])
    json.dump(dict(city="Buffalo", source="City of Buffalo open data, Neighborhoods (ekfg-mtu8)", hoods=out),
              open(OUT, "w"), indent=1)
    print(OUT, len(out))


if __name__ == "__main__":
    main(sys.argv[1])
