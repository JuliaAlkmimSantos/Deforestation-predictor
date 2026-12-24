import geopandas as gpd
import os
import rasterio
import torch
import torch.nn.functional as F
from rasterio.mask import mask
from shapely.geometry import mapping
from torch.utils.data import DataLoader, Dataset


class DeforestationPredictorLSTM:

    def __init__(
        self,
        raster_path,
        shapefile_path,
        model_path,
        model_type="resnet",          # NEW
        num_years=22,                  # NEW
        bands_per_variable=22,         # NEW
        num_variables=3,               # NEW
        has_static_band=True,          # NEW
        out_size=35,
        batch_size=8,
        threshold=0.5
    ):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.out_size = out_size
        self.batch_size = batch_size
        self.threshold = threshold
        self.model_type = model_type              # NEW
        self.num_years = num_years                # NEW
        self.bands_per_variable = bands_per_variable  # NEW
        self.num_variables = num_variables        # NEW
        self.has_static_band = has_static_band    # NEW

        # Load raster
        self.raster = rasterio.open(raster_path)

        # Load shapefile
        self.gdf = gpd.read_file(shapefile_path)

        if self.gdf.crs != self.raster.crs:
            self.gdf = self.gdf.to_crs(self.raster.crs)

        # Load model
        self.model = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False
        )
        self.model.eval()
        self.model.to(self.device)

        print("Model loaded successfully.")

    def _create_dataset(self):

        raster = self.raster
        out_size = self.out_size
        model_type = self.model_type                    # NEW
        num_years = self.num_years                      # NEW
        bands_per_variable = self.bands_per_variable    # NEW
        num_variables = self.num_variables              # NEW
        has_static_band = self.has_static_band          # NEW

        class InferenceDataset(Dataset):

            def __init__(self, gdf):
                self.gdf = gdf.reset_index(drop=True)

            def __len__(self):
                return len(self.gdf)

            def __getitem__(self, idx):

                row = self.gdf.iloc[idx]
                geom = [mapping(row.geometry)]

                patch, _ = mask(raster, geom, crop=True)
                patch = patch.astype("float32")
                patch_tensor = torch.tensor(patch)

                patch_tensor = F.interpolate(
                    patch_tensor.unsqueeze(0),
                    size=(out_size, out_size),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)

                if model_type in ("cnn_lstm", "cnn_lstm_delta", "cnn_lstm_combined"):
                    time_steps = []
                    for t in range(num_years):
                        bands_for_year = []
                        for v in range(num_variables):
                            bands_for_year.append(patch_tensor[v * bands_per_variable + t])
                        if has_static_band:
                            bands_for_year.append(patch_tensor[-1])
                        time_steps.append(torch.stack(bands_for_year, dim=0))

                    sequence = torch.stack(time_steps, dim=0)

                    if model_type == "cnn_lstm_delta":
                        deltas = sequence[1:] - sequence[:-1]
                        return deltas

                    elif model_type == "cnn_lstm_combined":
                        deltas = torch.zeros_like(sequence)
                        deltas[1:] = sequence[1:] - sequence[:-1]
                        combined = torch.cat([sequence, deltas], dim=1)
                        return combined

                    else:
                        return sequence
                else:
                    return patch_tensor
        return InferenceDataset(self.gdf)

    # run_inference and save_results stay exactly the same
    # ---------------------------------------------------
    # Run Inference
    # ---------------------------------------------------

    def run_inference(self):

        dataset = self._create_dataset()

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False
        )

        all_probs = []
        all_preds = []

        with torch.no_grad():
            for patches in loader:

                patches = patches.to(self.device)

                logits = self.model(patches).flatten()
                probs = torch.sigmoid(logits)

                preds = (probs >= self.threshold).long()

                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        self.gdf["prob_deforestation"] = all_probs
        self.gdf["pred_deforestation"] = all_preds

        print("Inference complete.")
        return self.gdf

    # ---------------------------------------------------
    # Save Results
    # ---------------------------------------------------

    def save_results(self, output_dir, prefix="predicted_deforestation"):

        os.makedirs(output_dir, exist_ok=True)

        geojson_path = os.path.join(output_dir, prefix + ".geojson")
        shp_path = os.path.join(output_dir, prefix + ".shp")
        csv_path = os.path.join(output_dir, prefix + ".csv")

        self.gdf.to_file(geojson_path, driver="GeoJSON")
        print("Saved GeoJSON:", geojson_path)

        self.gdf.to_file(shp_path, driver="ESRI Shapefile")
        print("Saved Shapefile:", shp_path)
