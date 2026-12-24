"""
Turn the thesis prediction exports (GeoJSON / shapefiles of 3 x 3 km cells) into compact JSON the
site can draw and animate in the browser.

Output: site/public/data/cells_aoi{1,2}_{cnn,lstm}.json

    {
      "aoi": 1, "model": "cnn", "year": 2023, "threshold": 0.48,
      "grid": {"cols": 55, "rows": 49, "lon0": -52.49, "lat0": -2.02, "dlon": 0.0269, "dlat": 0.0269},
      "cells": [[col, row, prob, pred, label, prev], ...]
    }

`label` is the observed state in the evaluation year (1 = deforested), `prev` the state the year
before (1 = already deforested when the model was trained). Together with `pred` they give the six
legend classes used in the thesis maps:

    prev=1 label=1 pred=1  persistent, predicted   (yellow)
    prev=0 label=1 pred=1  new, caught             (green)
    prev=0 label=1 pred=0  new, missed             (red)
    prev=1 label=1 pred=0  persistent, missed      (white in the thesis)
    label=0 pred=1         false positive          (brown)
    label=0 pred=0         true negative           (black)

Usage:
    python scripts/build_site_data.py --drive C:/Users/USER/deforestation-drive
"""
from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "public" / "data"

# Where each product lives inside the Drive folder (relative to its root).
# pred: cell polygons with prob_deforestation / pred_deforestation
# label: observed deforestation in the evaluation year (column name given)
# prev: observed deforestation the year before (column name given)
SOURCES = {
    ("aoi1", "cnn"): dict(
        threshold=0.48,
        pred="EE_exports/Test4_CNN_images/debug_aoi1_predicted_deforestation_2023_t048.zip",
        label=("EE_exports/Test4_CNN_images/data_defor_2023/defor_2023_data.shp", "defor_2023"),
        prev=("EE_exports/Test4_CNN_images/grid_labels/grid_defor_labels.shp", "defor_2022"),
    ),
    ("aoi1", "lstm"): dict(
        threshold=0.98,
        pred="EE_exports/Test_CNN_LSTM/Test6_LSTM_AOI1/aoi1_lstm_predicted_2023.geojson",
        label=("EE_exports/Test4_CNN_images/data_defor_2023/defor_2023_data.shp", "defor_2023"),
        prev=("EE_exports/Test4_CNN_images/grid_labels/grid_defor_labels.shp", "defor_2022"),
    ),
    ("aoi2", "cnn"): dict(
        threshold=0.39,
        pred="EE_exports/Tests_aoi2/Test2_prediction_2023/predicted_deforestation_2023_t0.39.geojson",
        label=("EE_exports/Tests_aoi2/Test2_prediction_2023/aoi2_grid_defor_2023.zip", "defor_2023"),
        prev=("EE_exports/Tests_aoi2/Test1_CNN_performance/aoi2_grid_defor_2022.zip", "defor_2022"),
    ),
    ("aoi2", "lstm"): dict(
        threshold=0.73,
        pred="EE_exports/Test_CNN_LSTM/Test2_prediction_2023/lstm_predicted_2023.geojson",
        label=("EE_exports/Tests_aoi2/Test2_prediction_2023/aoi2_grid_defor_2023.zip", "defor_2023"),
        prev=("EE_exports/Tests_aoi2/Test1_CNN_performance/aoi2_grid_defor_2022.zip", "defor_2022"),
    ),
}


def read_any(path: Path) -> gpd.GeoDataFrame:
    """Read a GeoJSON, a shapefile, or a zip that contains one shapefile/GeoJSON."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith((".shp", ".geojson", ".json"))]
        if not names:
            raise FileNotFoundError(f"no vector file inside {path}")
        return gpd.read_file(f"zip://{path.as_posix()}!{names[0]}")
    return gpd.read_file(path)


def grid_index(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Assign integer col/row to each cell from its centroid, west->east and north->south."""
    lons = sorted(df["clon"].round(5).unique())
    lats = sorted(df["clat"].round(5).unique(), reverse=True)
    dlon = min(b - a for a, b in zip(lons, lons[1:]))
    dlat = min(a - b for a, b in zip(lats, lats[1:]))
    lon0, lat0 = lons[0], lats[0]
    df = df.copy()
    df["col"] = ((df["clon"] - lon0) / dlon).round().astype(int)
    df["row"] = ((lat0 - df["clat"]) / dlat).round().astype(int)
    grid = dict(cols=int(df["col"].max()) + 1, rows=int(df["row"].max()) + 1,
                lon0=round(lon0 - dlon / 2, 6), lat0=round(lat0 + dlat / 2, 6),
                dlon=round(dlon, 6), dlat=round(dlat, 6))
    return df, grid


def to_int(series: pd.Series) -> pd.Series:
    return series.fillna(0).astype(float).round().astype(int)


def build(drive: Path, aoi: str, model: str, src: dict) -> dict:
    pred = read_any(drive / src["pred"])
    # Shapefiles truncate field names to 10 characters.
    pred = pred.rename(columns={"prob_defor": "prob_deforestation", "pred_defor": "pred_deforestation"})
    pred = pred[["grid_id", "clon", "clat", "prob_deforestation", "pred_deforestation"]].copy()

    lab_path, lab_col = src["label"]
    label = read_any(drive / lab_path)[["grid_id", lab_col]].rename(columns={lab_col: "label"})
    prev_path, prev_col = src["prev"]
    prev = read_any(drive / prev_path)[["grid_id", prev_col]].rename(columns={prev_col: "prev"})

    df = pred.merge(label, on="grid_id", how="left").merge(prev, on="grid_id", how="left")
    missing = int(df["label"].isna().sum())
    if missing:
        # Edge cells outside the MapBiomas footprint have no label; the thesis excluded them too.
        print(f"  note: dropping {missing} cells with no {lab_col} label")
        df = df[df["label"].notna()]
    df["label"] = to_int(df["label"])
    df["prev"] = to_int(df["prev"])
    df["pred"] = to_int(df["pred_deforestation"])
    df, grid = grid_index(df)

    cells = [[int(r.col), int(r.row), round(float(r.prob_deforestation), 4), int(r.pred), int(r.label), int(r.prev)]
             for r in df.itertuples(index=False)]
    counts = dict(
        persistent_predicted=int(((df.prev == 1) & (df.label == 1) & (df.pred == 1)).sum()),
        new_caught=int(((df.prev == 0) & (df.label == 1) & (df.pred == 1)).sum()),
        new_missed=int(((df.prev == 0) & (df.label == 1) & (df.pred == 0)).sum()),
        persistent_missed=int(((df.prev == 1) & (df.label == 1) & (df.pred == 0)).sum()),
        false_positive=int(((df.label == 0) & (df.pred == 1)).sum()),
        true_negative=int(((df.label == 0) & (df.pred == 0)).sum()),
    )
    acc = (((df.label == 1) & (df.pred == 1)) | ((df.label == 0) & (df.pred == 0))).mean()
    print(f"  {aoi} {model}: {len(df)} cells, accuracy {acc:.3f}, {counts}")
    return dict(aoi=int(aoi[-1]), model=model, year=2023, threshold=src["threshold"],
                grid=grid, counts=counts, cells=cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True, help="local copy of the Drive folder")
    ap.add_argument("--only", nargs="*", help="e.g. aoi1_lstm")
    args = ap.parse_args()
    drive = Path(args.drive)
    OUT.mkdir(parents=True, exist_ok=True)
    for (aoi, model), src in SOURCES.items():
        key = f"{aoi}_{model}"
        if args.only and key not in args.only:
            continue
        print(f"[{key}]")
        try:
            data = build(drive, aoi, model, src)
        except FileNotFoundError as exc:
            print(f"  skipped: {exc}")
            continue
        out = OUT / f"cells_{key}.json"
        out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"  wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
