# Monocular depth estimation and obstacle distance on KITTI

Single-cell Google Colab notebook (T4 GPU) that compares monocular depth models against LiDAR ground truth on KITTI raw, estimates the distance to obstacles detected by YOLO, and measures robustness to synthetic fog, rain and low light.

![Qualitative results](results/qualitative.png)

## Setup

| Item | Value |
|---|---|
| Data | KITTI raw `2011_09_26`, drives 0001 / 0005 / 0011 (urban), projected Velodyne LiDAR as ground truth |
| Evaluation | 150 frames, depth range 1–80 m, ~2.8 M LiDAR points; 60 frames for robustness |
| Obstacles | 833 YOLO detections (car, person, bicycle, truck, bus, motorcycle) with ≥ 3 LiDAR points in the box |
| Depth models | MiDaS 3.1 SwinV2-T (relative), Depth Anything V2 Small (relative), Depth Anything V2 Small Metric Outdoor (metric) |
| Obstacle baseline | Pinhole geometry `d = f · H / h` (known class height H, box height h) |

**Scale alignment.** Relative models output depth up to an unknown scale and shift. As in the standard zero-shot protocol, they are aligned per image by least squares on the LiDAR points of that same image. Their scores are therefore *oracle-aligned*: they cannot be reached without a LiDAR at inference time. The **metric model and the geometric baseline use no ground truth**, so only they are directly deployable.

## Results

### Dense depth (150 frames, 1–80 m)

| Model | Uses LiDAR at inference | AbsRel ↓ | RMSE (m) ↓ | MAE (m) ↓ | δ<1.25 ↑ | Params | Latency T4 |
|---|---|---|---|---|---|---|---|
| MiDaS 3.1 SwinV2-T | yes (alignment) | 0.123 | 7.24 | 2.93 | 87.1 % | 40.9 M | 47 ms |
| Depth Anything V2-S | yes (alignment) | **0.091** | 5.42 | **2.15** | **91.7 %** | 24.8 M | 81 ms |
| Depth Anything V2-S Metric | **no** | 0.095 | **4.82** | 2.15 | 89.2 % | 24.8 M | 81 ms |

### Obstacle distance (833 obstacles, median depth inside the box vs median LiDAR)

| Method | Uses LiDAR at inference | MAE (m) ↓ | AbsRel ↓ | δ<1.25 ↑ |
|---|---|---|---|---|
| Geometric `f·H/h` | no | 3.54 | 0.200 | 74.9 % |
| MiDaS 3.1 SwinV2-T | yes | 4.17 | 0.153 | 81.8 % |
| Depth Anything V2-S | yes | 2.69 | **0.101** | **92.3 %** |
| **Depth Anything V2-S Metric** | **no** | **2.59** | 0.105 | 90.9 % |

![Obstacle distance vs LiDAR](results/obstacle_scatter.png)

### Error vs distance

| Range | MiDaS AbsRel | DA-V2 rel. AbsRel | DA-V2 Metric AbsRel | DA-V2 Metric MAE |
|---|---|---|---|---|
| 0–10 m | 0.060 | 0.050 | 0.058 | 0.44 m |
| 10–20 m | 0.102 | 0.078 | 0.090 | 1.32 m |
| 20–30 m | 0.200 | 0.135 | 0.110 | 2.68 m |
| 30–50 m | 0.269 | 0.180 | 0.161 | 6.21 m |
| 50–80 m | 0.218 | 0.190 | 0.226 | 13.66 m |

![Error vs distance](results/error_vs_distance.png)

### Robustness to synthetic degradations (60 frames, severity 0–4)

![Degradation examples](results/degradation_examples.png)
![Robustness curves](results/robustness_curves.png)

| Model | Clear δ<1.25 | Fog 4 | Rain 4 | Low light 4 |
|---|---|---|---|---|
| MiDaS 3.1 SwinV2-T | 86.1 % | 82.6 % | 52.1 % | 63.8 % |
| Depth Anything V2-S (rel.) | 91.4 % | 88.4 % | 87.9 % | 78.5 % |
| Depth Anything V2-S Metric | 88.6 % | 75.0 % | 32.6 % | **0.4 %** |

## Analysis

1. **Clear weather, short range: good results.** Below 20 m, the AbsRel is 0.05–0.09 and the MAE is about 1 m or less. This is the range that matters most for collision warning.
2. **Best deployable model: Depth Anything V2 Metric.** Without any LiDAR, it estimates obstacle distance with a 2.6 m MAE and 91 % δ<1.25. It beats the geometric baseline (3.5 m, 75 %) and matches the oracle-aligned relative models.
3. **Error grows with distance.** The relative error roughly triples between 0–10 m and 30–50 m. Beyond 50 m the MAE exceeds 11 m for every model: a single camera is not reliable at long range.
4. **The metric model is fragile in bad conditions.** At high severity it degrades much more than the relative models: δ<1.25 drops to 33 % in heavy rain and 0.4 % in very low light, so its absolute scale collapses. The relative models look more robust partly because they are re-aligned on LiDAR in every degraded image, which absorbs scale errors.
5. **Speed.** On a T4, MiDaS SwinV2-T runs at ~21 FPS and Depth Anything V2-S at ~12 FPS (fp16). This is not yet real time on embedded hardware.

## Limitations

- Small evaluation set: 150 frames from 3 drives recorded on the same day, with correlated consecutive frames. The results are indicative, not a full KITTI Eigen-split benchmark.
- Ground truth is raw, sparse LiDAR, not the denser KITTI depth-completion ground truth.
- Fog, rain and low light are **synthetic** degradations of clear-weather images, not real adverse-weather data.
- The relative-model scores rely on per-image LiDAR alignment (see Setup).
- Latency was measured on a T4 GPU only; no embedded (Jetson) deployment yet.

## Next steps

- Evaluate on the KITTI Eigen test split and on real adverse-weather data (e.g. DENSE / Seeing Through Fog).
- Align relative models with a single global scale, or with the camera height on a ground plane, instead of per-image LiDAR.
- Export the metric model to ONNX / TensorRT and measure latency on a Jetson.

## Contents

| File | Description |
|---|---|
| `depth_estimation_kitti_colab.ipynb` | Notebook with code and outputs |
| `results/global_metrics.csv` | Dense metrics, parameters, latency, FPS, VRAM per model |
| `results/metrics_by_distance.csv` | Dense metrics per distance range |
| `results/obstacle_distances.csv` | One row per obstacle: LiDAR distance and each method's estimate |
| `results/obstacle_global.csv` | Obstacle-distance metrics per method |
| `results/robustness.csv` | Metrics per model, degradation and severity |
| `results/*.png` | Figures shown above |

## Run

Open the notebook in Google Colab, set the runtime to a T4 GPU, and run the cell. It downloads about 2–3 GB of KITTI raw data and writes everything to `/content/depth_project/results`.
