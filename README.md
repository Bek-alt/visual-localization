# 🗺️ Visual Localization with Feature Matching

A computer vision system that answers: **"Where was this photo taken?"**

Given a database of images with known locations and a query image, the system finds the best match using feature detection, descriptor matching, and geometric verification — the same core technology used in **Microsoft HoloLens**, **Google Maps Live View**, and **autonomous driving systems**.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)

---

## 🧠 How It Works

```
Query Photo (unknown location)
         │
         ▼
┌─────────────────────┐
│  Feature Detection  │  SIFT detects thousands of keypoints
│  (SIFT / ORB)       │  Each keypoint → 128-dim descriptor vector
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Descriptor Matching│  Find nearest neighbors in descriptor space
│  + Lowe's Ratio Test│  Filter ambiguous matches
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Geometric          │  RANSAC estimates Homography matrix H
│  Verification       │  Separates inliers from outlier matches
│  (RANSAC)           │
└─────────┬───────────┘
          │
          ▼
   Best Match = Estimated Location
```

---

## 📐 Mathematics Used

| Concept | Where |
|---|---|
| Descriptor vectors ∈ ℝ¹²⁸ | `feature_matching.py` |
| Euclidean distance (L2 norm) | Lowe's ratio test |
| Homography matrix H (3×3) | `geometry.py` |
| Direct Linear Transform (DLT) | Solving for H |
| RANSAC | Robust estimation |
| SVD decomposition | Camera pose recovery |
| Rotation matrix R, translation t | Camera localization |

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run synthetic demo (no photos needed)
```bash
cd src
python demo.py --synthetic
```

### 3. Run with your own photos
```
data/
├── database/    ← put 5-10 photos of a place here
└── query/       ← put 1 photo of the same place here
```
```bash
cd src
python demo.py
```

---

## 📁 Project Structure

```
visual_localization/
├── src/
│   ├── demo.py              # Main entry point
│   ├── feature_matching.py  # SIFT / ORB detection & matching
│   ├── geometry.py          # Homography, RANSAC, camera pose
│   └── localizer.py         # Database + localization pipeline
├── data/
│   ├── database/            # Reference images (known locations)
│   └── query/               # Query images (unknown location)
├── outputs/                 # Results saved here
└── requirements.txt
```

---

## 📸 Output Examples

The system generates three visualizations:

- **`localization_result.png`** — Query vs best match + confidence score
- **`feature_matches.png`** — Lines connecting matched keypoints
- **`geometry_verification.png`** — Inliers (green) vs outliers (red) after RANSAC

---

## 🔬 Algorithms

### SIFT (Scale-Invariant Feature Transform)
Detects keypoints that are stable across scale, rotation, and lighting changes. Each keypoint is described by a 128-dimensional histogram of local gradients.

### Lowe's Ratio Test
For each match, compares the distance to the best vs second-best neighbor. Rejects ambiguous matches where the ratio exceeds a threshold (default 0.75).

### RANSAC (Random Sample Consensus)
Robustly estimates the homography matrix despite incorrect matches (outliers):
1. Randomly sample 4 point pairs
2. Estimate H from those 4 points
3. Count matches consistent with H (inliers)
4. Repeat → keep best H

### Homography Matrix
3×3 matrix mapping points between image planes:
```
p₂ = H · p₁  (homogeneous coordinates)
```

---

## 🔗 Related Work

- [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork) — deep learning keypoint detector
- [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork) — deep learning matcher (Microsoft Spatial AI Lab)
- [COLMAP](https://colmap.github.io/) — full 3D reconstruction pipeline

---

## ⚠️ Disclaimer
Built as a portfolio/learning project. Not production-ready.
# visual-localization
