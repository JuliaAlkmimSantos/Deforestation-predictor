# Image assets for the Canopy field-notes redesign

Place each image at the listed path. Figures keep their intended aspect ratio and show the filename until the image is present. A missing image is deliberate: use the thesis/source image rather than an invented replacement.

## `/public/story/`

| Filename | Ratio | Description |
|---|---:|---|
| `hero-aoi1-satellite.png` | 16:9 | Satellite view of AOI1 and its pasture frontier. |
| `door-project.png` | 4:3 | Prediction map crop for the project path card. |
| `door-system.png` | 4:3 | Sketch of the data-to-prediction pipeline. |
| `problem-1-canopy.png` | 4:5 | Intact Amazon canopy. |
| `problem-2-pasture.png` | 4:5 | Pasture edge advancing into forest. |
| `problem-3-roads.png` | 4:5 | Fishbone pattern of unofficial roads. |
| `problem-4-mining.png` | 4:5 | Mining pits in AOI2. |
| `problem-5-fire.png` | 4:5 | Burn scars near standing forest. |
| `aoi1-landcover-2000.png` | 1:1 | MapBiomas land cover of AOI1 in 2000. |
| `aoi1-landcover-2022.png` | 1:1 | MapBiomas land cover of AOI1 in 2022. |
| `indigenous-territories-map.png` | 4:3 | Study areas and nearest Indigenous territories. |
| `idea-1-public-data.png` | 1:1 | MapBiomas/INPE platform screenshot. |
| `idea-end-goal.png` | 4:3 | Pasture, roads, mining, fire and crops converging on forest. |
| `timeline-1-csv.png` | 4:3 | First step: distance tables per grid cell. |
| `timeline-2-xgboost.png` | 4:3 | Autoencoder and XGBoost prototype, approximately 60% accuracy. |
| `timeline-3-cnn.png` | 4:3 | Distance rasters and ResNet-18 CNN. |
| `timeline-4-aoi2.png` | 4:3 | Second area and CNN-LSTM model. |
| `timeline-5-diagnostics.png` | 4:3 | Diagnostics, window tests and fire analysis. |
| `data-aoi-overview.png` | 16:9 | Overview map of the two study areas. |
| `data-aoi1-satellite.png` | 1:1 | Satellite view of AOI1. |
| `data-aoi2-satellite.png` | 1:1 | Satellite view of AOI2. |
| `data-1-classification.png` | 1:1 | Yearly MapBiomas land-cover classification. |
| `data-2-binary-mask.png` | 1:1 | Binary activity mask (1 where present, 0 elsewhere). |
| `data-4-band-stack.png` | 1:1 | Yearly distance bands stacked into model input. |
| `data-5-grid-labels.png` | 1:1 | 3 × 3 km cells with binary deforestation labels. |
| `data-grip-roads.png` | 3:2 | GRIP4 road layer, 2011 snapshot. |
| `methods-patch.png` | 1:1 | 35 × 35 input patch with grid lines. |
| `methods-block-split.png` | 16:9 | Spatial train/test split by 20 km blocks. |
| `results-var-pasture.png` | 4:3 | Pasture variable diagnostic. |
| `results-var-mining.png` | 4:3 | Mining variable diagnostic. |
| `results-var-roads.png` | 4:3 | Roads variable diagnostic. |
| `next-1-fire.png` | 1:1 | Next step: add fire scars as a predictor. |
| `next-2-roads.png` | 1:1 | Next step: add dynamic informal roads. |
| `next-3-architecture.png` | 1:1 | Next step: architecture for distance and yearly-change signals. |
| `results-live-placeholder.png` | 16:9 | Placeholder area for future interactive model output. |
| `system-1-collection.png` | 4:3 | Earth Engine collection and data selection. |
| `system-2-processing.png` | 4:3 | Processing and distance-band image. |
| `system-3-training.png` | 4:3 | Colab training log or loss curve. |
| `system-4-visualisation.png` | 4:3 | Prediction map visualisation. |

## `/public/figures/`

| Filename | Ratio | Description |
|---|---:|---|
| `fig_band_deforestation_2000.png` | 1:1 | Distance band: past deforestation, 2000. |
| `fig_band_pasture_2000.png` | 1:1 | Distance band: pasture, 2000. |
| `fig_band_mining_2000.png` | 1:1 | Distance band: mining, 2000. |
| `fig_band_roads_2011.png` | 1:1 | Distance band: roads, 2011. |
| `fig_map_aoi1_cnn.png` | 1:1 | Prediction map: AOI1 CNN. |
| `fig_map_aoi1_lstm.png` | 1:1 | Prediction map: AOI1 CNN-LSTM. |
| `fig_map_aoi2_cnn.png` | 1:1 | Prediction map: AOI2 CNN. |
| `fig_map_aoi2_lstm.png` | 1:1 | Prediction map: AOI2 CNN-LSTM. |
| `fig_profiles_aoi1_cnn.png` | 4:3 | Temporal profiles: AOI1 CNN. |
| `fig_profiles_aoi1_lstm.png` | 4:3 | Temporal profiles: AOI1 CNN-LSTM. |
| `fig_profiles_aoi2_cnn.png` | 4:3 | Temporal profiles: AOI2 CNN. |
| `fig_profiles_aoi2_lstm.png` | 4:3 | Temporal profiles: AOI2 CNN-LSTM. |
| `fig_roc_aoi1_cnn.png` | 1:1 | ROC curve: AOI1 CNN. |
| `fig_roc_aoi1_lstm.png` | 1:1 | ROC curve: AOI1 CNN-LSTM. |
| `fig_roc_aoi2_cnn.png` | 1:1 | ROC curve: AOI2 CNN. |
| `fig_roc_aoi2_lstm.png` | 1:1 | ROC curve: AOI2 CNN-LSTM. |
| `fig_cm_aoi1_cnn.png` | 1:1 | Confusion matrix: AOI1 CNN. |
| `fig_cm_aoi1_lstm.png` | 1:1 | Confusion matrix: AOI1 CNN-LSTM. |
| `fig_cm_aoi2_cnn.png` | 1:1 | Confusion matrix: AOI2 CNN. |
| `fig_cm_aoi2_lstm.png` | 1:1 | Confusion matrix: AOI2 CNN-LSTM. |
| `fig_arch_cnn.png` | 4:3 | Thesis architecture figure: CNN. |
| `fig_arch_cnn_lstm.png` | 4:3 | Thesis architecture figure: CNN-LSTM. |
| `fig_pipeline_flowchart.png` | 16:9 | Thesis flowchart from collection through prediction output. |
