"""
Export the imagery used by the portfolio site (site/public/story) from Google Earth Engine.

What it produces
----------------
landcover/aoi{1,2}/{year}.png   MapBiomas Collection 10 land cover, one frame per year 2000-2023
                                 (the "living satellite map" year scrubber).
aoi{1,2}-landcover-2000.png      Large single frames used by the before/after comparison.
aoi{1,2}-landcover-2022.png
observed-2023/aoi{1,2}.png       Forest in 2022 that is no longer forest in 2023, over a muted base
                                 (the "observed" half of the observed-vs-predicted slider).
hero-aoi1-satellite.png          Sentinel-2 true-colour composite, dry season 2023, 16:9.
data-aoi{1,2}-satellite.png      Sentinel-2 true-colour composite of each study area, 1:1.
problem-1-canopy.png ...         Five 4:5 Sentinel-2 crops for the Problem story
problem-5-fire.png               (canopy, pasture edge, fishbone roads, Carajas mine, burn scars).
data-1-classification.png        MapBiomas 2022 classification of AOI2 (step 1 of "how a map becomes a number").
data-2-binary-mask.png           Pasture mask of AOI2 in 2000 (step 2).
data-grip-roads.png              GRIP4 road layer over AOI1 land cover.
data-aoi-overview.png            Both study areas drawn over the Legal Amazon.

Setup
-----
    pip install earthengine-api requests pillow
    earthengine authenticate          # opens a browser once; token is stored locally
    python scripts/export_site_images.py                 # everything
    python scripts/export_site_images.py --only landcover  # one group
    python scripts/export_site_images.py --list            # show groups

Nothing is written to Google Drive: every image is fetched through getThumbURL and saved straight
into site/public/story. Re-running skips files that already exist unless --force is given.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import requests

try:
    import ee
except ImportError:  # pragma: no cover
    sys.exit("earthengine-api is not installed: pip install earthengine-api")

PROJECT = "alien-span-474611-v8"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "public" / "story"

# Study areas exactly as in the thesis appendix (lon, lat).
AOI = {
    1: [[-52.492676, -3.348922], [-52.492676, -2.021065], [-51.020508, -2.021065],
        [-51.020508, -3.348922], [-52.492676, -3.348922]],
    2: [[-51.314203, -6.883175], [-51.314203, -5.552995], [-49.831263, -5.552995],
        [-49.831263, -6.883175], [-51.314203, -6.883175]],
}

# Same coverage asset the thesis pipeline used for mining; newer collections are tried first.
MAPBIOMAS_COVERAGE = ("projects/mapbiomas-public/assets/brazil/lulc/collection10_1/"
                      "mapbiomas_brazil_collection10_1_coverage_v1")
MAPBIOMAS_COVERAGE_FALLBACK = ("projects/mapbiomas-public/assets/brazil/lulc/collection10/"
                               "mapbiomas_brazil_collection10_coverage_v2")
GRIP4_ROADS = "projects/alien-span-474611-v8/assets/GRIP4_Region2_vector_shp"
LEGAL_AMAZON = "projects/alien-span-474611-v8/assets/Limites_Amazonia_Legal_2024_shp"
S2 = "COPERNICUS/S2_SR_HARMONIZED"

YEARS = list(range(2000, 2024))
FOREST_CLASSES = [3, 4, 5, 6, 49]

# Official MapBiomas Collection 10 legend colours, indexed by class code (0..75).
MAPBIOMAS_COLOURS = {
    0: "000000", 1: "1f8d49", 3: "1f8d49", 4: "7dc975", 5: "04381d", 6: "026975", 49: "02d659",
    10: "d6bc74", 11: "519799", 12: "d6bc74", 32: "fc8114", 29: "ffaa5f", 50: "ad5100", 13: "d89f5c",
    14: "ffefc3", 15: "edde8e", 18: "e974ed", 19: "c27ba0", 39: "f5b3c8", 20: "db7093", 40: "c71585",
    62: "ff69b4", 41: "f54ca9", 36: "d082de", 46: "d68fe2", 47: "9932cc", 35: "9065d0", 48: "e6ccff",
    9: "7a5900", 21: "ffefc3", 22: "d4271e", 23: "ffa07a", 24: "d4271e", 30: "9c0027", 25: "db4d4f",
    26: "0000ff", 33: "2532e4", 31: "091077", 27: "ffffff",
}
MAPBIOMAS_PALETTE = [MAPBIOMAS_COLOURS.get(i, "000000") for i in range(76)]

# Site palette (green + terracotta/brown/red). Used for the derived maps so they match the UI.
FOREST = "0F3B2E"
MOSS = "1F5C43"
CLAY = "E8C4A8"
TERRACOTTA = "D2743F"
BROWN = "8C4A2B"
EARTH = "4E3426"  # dark umber for land that was already cleared
RED = "B5302A"
WATER = "16303A"


# --------------------------------------------------------------------------------------- helpers
def init():
    try:
        ee.Initialize(project=PROJECT)
    except Exception as exc:  # noqa: BLE001
        sys.exit(
            "Earth Engine refused the stored credentials.\n"
            "Run `earthengine authenticate` in a terminal (it opens a browser), then re-run.\n"
            f"Details: {exc}"
        )


def aoi_geom(n: int) -> ee.Geometry:
    return ee.Geometry.Polygon([AOI[n]])


def rect(center_lon: float, center_lat: float, width_km: float, height_km: float) -> ee.Geometry:
    """Axis-aligned rectangle of a given size in km centred on a point."""
    dlat = height_km / 111.32 / 2
    dlon = width_km / (111.32 * math.cos(math.radians(center_lat))) / 2
    return ee.Geometry.Rectangle([center_lon - dlon, center_lat - dlat, center_lon + dlon, center_lat + dlat])


def aoi_center(n: int) -> tuple[float, float]:
    lons = [p[0] for p in AOI[n][:4]]
    lats = [p[1] for p in AOI[n][:4]]
    return (min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2


def aoi_size_km(n: int) -> tuple[float, float]:
    lons = [p[0] for p in AOI[n][:4]]
    lats = [p[1] for p in AOI[n][:4]]
    lon0, lat0 = aoi_center(n)
    return ((max(lons) - min(lons)) * 111.32 * math.cos(math.radians(lat0)),
            (max(lats) - min(lats)) * 111.32)


def save(image: ee.Image, region: ee.Geometry, path: Path, width: int, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        print(f"  skip   {path.relative_to(ROOT)}")
        return
    params = {"region": region, "dimensions": width, "format": "png"}
    for attempt in range(3):
        try:
            url = image.getThumbURL(params)
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            path.write_bytes(r.content)
            print(f"  wrote  {path.relative_to(ROOT)}  ({len(r.content) // 1024} KB)")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"  retry  {path.name}: {exc}")
            time.sleep(5 * (attempt + 1))
    print(f"  FAILED {path.name}")


def mapbiomas() -> ee.Image:
    try:
        img = ee.Image(MAPBIOMAS_COVERAGE)
        img.bandNames().getInfo()
        return img
    except Exception:  # noqa: BLE001
        print(f"  (falling back to {MAPBIOMAS_COVERAGE_FALLBACK})")
        return ee.Image(MAPBIOMAS_COVERAGE_FALLBACK)


def landcover(year: int) -> ee.Image:
    return mapbiomas().select(f"classification_{year}")


def land_classes(year: int) -> ee.Image:
    """0 = other land, 1 = forest, 2 = water (MapBiomas classes)."""
    lc = landcover(year)
    forest = lc.remap(FOREST_CLASSES, [1] * len(FOREST_CLASSES), 0)
    water = lc.remap([26, 33, 31], [1, 1, 1], 0)
    # Keep the MapBiomas footprint as the mask so the area outside Brazil stays transparent.
    return ee.Image(0).where(forest, 1).where(water, 2).updateMask(lc.mask())


def landcover_vis(year: int) -> ee.Image:
    return landcover(year).visualize(min=0, max=75, palette=MAPBIOMAS_PALETTE)


def s2_true_colour(region: ee.Geometry, year: int = 2023) -> ee.Image:
    col = (ee.ImageCollection(S2)
           .filterBounds(region)
           .filterDate(f"{year}-06-01", f"{year}-10-15")
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 25))
           .map(_mask_s2_clouds))
    img = col.median().clip(region)
    return img.visualize(bands=["B4", "B3", "B2"], min=200, max=2600, gamma=1.25)


def s2_swir_colour(region: ee.Geometry, year: int = 2023) -> ee.Image:
    """SWIR false colour (B12, B8, B4): fresh burn scars read dark red-purple, pasture bright green."""
    col = (ee.ImageCollection(S2)
           .filterBounds(region)
           .filterDate(f"{year}-08-01", f"{year}-11-15")
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 25))
           .map(_mask_s2_clouds))
    img = col.median().clip(region)
    return img.visualize(bands=["B12", "B8", "B4"], min=200, max=4000, gamma=1.1)


def _mask_s2_clouds(img: ee.Image) -> ee.Image:
    scl = img.select("SCL")
    good = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    return img.updateMask(good)


# ------------------------------------------------------------------------------------------ jobs
def job_landcover(force: bool) -> None:
    """Year frames for the scrubber plus the two large comparison frames per AOI."""
    for n in (1, 2):
        g = aoi_geom(n)
        for y in YEARS:
            save(landcover_vis(y), g, OUT / "landcover" / f"aoi{n}" / f"{y}.png", 1024, force)
        save(landcover_vis(2000), g, OUT / f"aoi{n}-landcover-2000.png", 1600, force)
        save(landcover_vis(2022), g, OUT / f"aoi{n}-landcover-2022.png", 1600, force)


def job_observed(force: bool) -> None:
    """Forest lost between 2022 and 2023, drawn in site colours (observed side of the slider)."""
    for n in (1, 2):
        g = aoi_geom(n)
        lc22, lc23 = landcover(2022), landcover(2023)
        forest22 = lc22.remap(FOREST_CLASSES, [1] * len(FOREST_CLASSES), 0)
        forest23 = lc23.remap(FOREST_CLASSES, [1] * len(FOREST_CLASSES), 0)
        water = lc23.remap([26, 33, 31], [1, 1, 1], 0)
        cleared = forest22.And(forest23.Not())
        # 0 other, 1 forest, 2 water, 3 cleared in 2023
        cls = ee.Image(0).where(forest23, 1).where(water, 2).where(cleared, 3)
        vis = cls.visualize(min=0, max=3, palette=[EARTH, FOREST, WATER, TERRACOTTA])
        save(vis, g, OUT / "observed-2023" / f"aoi{n}.png", 1024, force)


def job_satellite(force: bool) -> None:
    """True-colour composites of the study areas and the 16:9 hero."""
    for n in (1, 2):
        g = aoi_geom(n)
        save(s2_true_colour(g), g, OUT / f"data-aoi{n}-satellite.png", 1600, force)
    lon, lat = aoi_center(1)
    _, h_km = aoi_size_km(1)
    hero = rect(lon, lat, h_km * 16 / 9, h_km)
    save(s2_true_colour(hero), hero, OUT / "hero-aoi1-satellite.png", 1920, force)


# Problem-story crops: (filename, lon, lat, width_km, note). Height is width * 5/4.
# Coordinates sit inside the study areas; adjust after a first look.
PROBLEM_CROPS = [
    ("problem-1-canopy.png", -51.60, -2.40, 16, "intact forest, north of the Transamazonica, AOI1"),
    ("problem-2-pasture.png", -51.72, -2.75, 16, "pasture lots cut into forest east of the Xingu, AOI1"),
    ("problem-3-roads.png", -51.40, -3.25, 24, "fishbone side roads off the Transamazonica, AOI1"),
    ("problem-4-mining.png", -50.17, -6.06, 14, "Carajas iron mine (Serra Norte), AOI2"),
    ("problem-5-fire.png", -50.60, -6.50, 20, "2023 burn scars at the pasture frontier, AOI2 (location found automatically)"),
]


MAPBIOMAS_FIRE = ("projects/mapbiomas-public/assets/brazil/fire/collection4/"
                  "mapbiomas_fire_collection4_annual_burned_coverage_v1")


def burn_hotspot(aoi: int, width_km: float, height_km: float, year: int = 2023) -> tuple[float, float]:
    """Centre of the window inside the AOI with the most MapBiomas burned area in `year`."""
    burned = ee.Image(MAPBIOMAS_FIRE).select(f"burned_coverage_{year}").gt(0).unmask(0)
    lons = [p[0] for p in AOI[aoi][:4]]
    lats = [p[1] for p in AOI[aoi][:4]]
    lon0, lat0 = aoi_center(aoi)
    dlon = width_km / (111.32 * math.cos(math.radians(lat0)))
    dlat = height_km / 111.32
    feats = []
    lon = min(lons) + dlon / 2
    while lon + dlon / 2 <= max(lons):
        lat = min(lats) + dlat / 2
        while lat + dlat / 2 <= max(lats):
            feats.append(ee.Feature(rect(lon, lat, width_km, height_km), {"lon": lon, "lat": lat}))
            lat += dlat / 2
        lon += dlon / 2
    stats = burned.reduceRegions(ee.FeatureCollection(feats), ee.Reducer.sum(), 300)
    best = stats.sort("sum", False).first().getInfo()["properties"]
    print(f"  burn hotspot AOI{aoi}: lon {best['lon']:.3f} lat {best['lat']:.3f} ({best['sum']:.0f} burned px at 300 m)")
    return best["lon"], best["lat"]


def fire_scene(region: ee.Geometry, year: int = 2023) -> ee.Image:
    """True colour after the fire season with that year's MapBiomas burn scars tinted terracotta."""
    base = s2_true_colour(region, year)
    burned = ee.Image(MAPBIOMAS_FIRE).select(f"burned_coverage_{year}").gt(0).selfMask()
    tint = burned.visualize(palette=[TERRACOTTA], opacity=0.75)
    return base.blend(tint)


def job_problem(force: bool) -> None:
    """Five 4:5 Sentinel-2 crops for the Problem story."""
    for name, lon, lat, w, note in PROBLEM_CROPS:
        print(f"  {name}: {note}")
        if "fire" in name:
            lon, lat = burn_hotspot(2, w, w * 5 / 4)
        g = rect(lon, lat, w, w * 5 / 4)
        img = fire_scene(g) if "fire" in name else s2_true_colour(g)
        save(img, g, OUT / name, 1200, force)


def job_data_steps(force: bool) -> None:
    """Steps of 'how a map becomes a number' plus the roads layer."""
    g2 = aoi_geom(2)
    save(landcover_vis(2022), g2, OUT / "data-1-classification.png", 1200, force)
    pasture = landcover(2000).eq(15)
    save(pasture.visualize(min=0, max=1, palette=[FOREST, CLAY]), g2, OUT / "data-2-binary-mask.png", 1200, force)

    g1 = aoi_geom(1)
    base = land_classes(2022).visualize(min=0, max=2, palette=[BROWN, FOREST, WATER])
    roads = ee.FeatureCollection(GRIP4_ROADS).filterBounds(g1)
    road_lines = ee.Image().paint(roads, 1, 2).visualize(palette=[TERRACOTTA])
    save(base.blend(road_lines), g1, OUT / "data-grip-roads.png", 1500, force)


def job_overview(force: bool) -> None:
    """Both AOIs drawn over the Legal Amazon, 16:9."""
    legal = ee.FeatureCollection(LEGAL_AMAZON)
    region = ee.Geometry.Rectangle([-74.5, -18.5, -43.0, 5.5])
    backdrop = ee.Image.constant(1).visualize(palette=["0A2A20"])  # outside Brazil: deep pine, never white
    land = land_classes(2022).visualize(min=0, max=2, palette=[BROWN, FOREST, WATER])
    base = backdrop.blend(land)
    outline = ee.Image().paint(legal, 1, 2).visualize(palette=[CLAY])
    boxes = ee.FeatureCollection([ee.Feature(aoi_geom(1)), ee.Feature(aoi_geom(2))])
    box_lines = ee.Image().paint(boxes, 1, 4).visualize(palette=[TERRACOTTA])
    save(base.blend(outline).blend(box_lines), region, OUT / "data-aoi-overview.png", 1920, force)


JOBS = {
    "landcover": job_landcover,
    "observed": job_observed,
    "satellite": job_satellite,
    "problem": job_problem,
    "data": job_data_steps,
    "overview": job_overview,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(JOBS), help="run only these groups")
    ap.add_argument("--force", action="store_true", help="overwrite files that already exist")
    ap.add_argument("--list", action="store_true", help="list groups and exit")
    args = ap.parse_args()
    if args.list:
        for k, fn in JOBS.items():
            print(f"{k:10s} {fn.__doc__.strip().splitlines()[0]}")
        return
    init()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (args.only or JOBS):
        print(f"[{name}]")
        JOBS[name](args.force)


if __name__ == "__main__":
    main()
