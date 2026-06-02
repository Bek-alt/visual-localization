"""
demo.py — Visual Localization Demo

This script demonstrates the full pipeline:
1. Creates a small image database (or loads from data/database/)
2. Takes a query image (or loads from data/query/)
3. Localizes the query against the database
4. Saves a visualization to outputs/

HOW TO USE:
-----------
Option A — Use your own photos (recommended):
  1. Put 5-10 photos of a place in data/database/
  2. Put 1 photo of the same place in data/query/
  3. Run: python demo.py

Option B — Synthetic demo (no photos needed):
  Run: python demo.py --synthetic

Tips for good results:
  - Photos of the same building/room from slightly different angles
  - Good lighting, not blurry
  - Some overlap between query and database images
"""

import os
import sys
import cv2
import numpy as np
import argparse
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from feature_matching import SIFTMatcher, visualize_matches
from geometry import GeometryEstimator, visualize_geometry
from localizer import ImageDatabase, VisualLocalizer


OUTPUT_DIR  = Path("../outputs")
DB_DIR      = Path("../data/database")
QUERY_DIR   = Path("../data/query")


def create_synthetic_images(n=8):
    """
    Generate synthetic images for demo purposes.
    Each image is a slightly transformed version of a base pattern.
    In a real project you'd use actual photos.
    """
    print("Generating synthetic database images...")

    # Base image: checkerboard + shapes (rich in features)
    base = np.zeros((480, 640, 3), dtype=np.uint8)

    # Checkerboard background
    for i in range(0, 480, 40):
        for j in range(0, 640, 40):
            if (i // 40 + j // 40) % 2 == 0:
                base[i:i+40, j:j+40] = (200, 200, 200)

    # Add distinctive shapes
    cv2.circle(base, (200, 200), 80, (0, 100, 255), -1)
    cv2.rectangle(base, (350, 100), (550, 300), (255, 100, 0), -1)
    cv2.circle(base, (450, 380), 60, (0, 255, 100), -1)
    cv2.putText(base, "SPATIAL AI", (100, 420),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)

    images = []
    for i in range(n):
        # Random small transformation: rotation + scale + brightness
        angle  = np.random.uniform(-15, 15)
        scale  = np.random.uniform(0.9, 1.1)
        tx     = np.random.uniform(-30, 30)
        ty     = np.random.uniform(-20, 20)

        M = cv2.getRotationMatrix2D((320, 240), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty

        transformed = cv2.warpAffine(base, M, (640, 480))

        # Random brightness
        factor = np.random.uniform(0.8, 1.2)
        transformed = np.clip(transformed * factor, 0, 255).astype(np.uint8)

        # Add noise
        noise = np.random.randint(-15, 15, transformed.shape, dtype=np.int16)
        transformed = np.clip(transformed.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        images.append(transformed)

    return base, images


def run_synthetic_demo():
    """Full demo with synthetic images."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 55)
    print("   VISUAL LOCALIZATION — SYNTHETIC DEMO")
    print("=" * 55)

    # Create synthetic images
    base_img, db_images = create_synthetic_images(n=8)

    # Create a query image — slight transform of base
    angle = 8.0
    M = cv2.getRotationMatrix2D((320, 240), angle, 0.95)
    M[0, 2] += 15
    query_image = cv2.warpAffine(base_img, M, (640, 480))
    query_image = np.clip(query_image.astype(np.int16) + np.random.randint(-10, 10, query_image.shape), 0, 255).astype(np.uint8)

    # ── Step 1: Build database ──
    print("\n[Step 1] Building image database...")
    matcher  = SIFTMatcher(max_keypoints=3000)
    database = ImageDatabase(matcher)

    for i, img in enumerate(db_images):
        database.add_image(img, f"location_{i+1:02d}.jpg")

    # ── Step 2: Localize query ──
    print("\n[Step 2] Localizing query image...")
    localizer = VisualLocalizer(database, use_geometry=True)
    results   = localizer.localize(query_image, top_k=3, verbose=True)

    # ── Step 3: Visualize ──
    print("\n[Step 3] Saving visualizations...")
    best = results[0]
    fig  = localizer.visualize_result(
        query_image, best,
        save_path=str(OUTPUT_DIR / "localization_result.png")
    )
    plt.close(fig)

    # Also save feature matching visualization
    db_img    = database.images[best["db_index"]]
    match_fig = visualize_matches(
        query_image, db_img,
        best["q_kp"], best["db_kp"],
        best["matches"],
        title=f"SIFT Matches: query → {best['name']}"
    )
    match_fig.savefig(str(OUTPUT_DIR / "feature_matches.png"), dpi=150, bbox_inches="tight")
    plt.close(match_fig)

    # Geometry visualization
    if best["mask"] is not None and len(best.get("pts_q", [])) > 0:
        geo_fig = visualize_geometry(
            query_image, db_img,
            best["pts_q"], best["pts_db"],
            best["mask"],
            title="Geometric Verification (RANSAC)"
        )
        geo_fig.savefig(str(OUTPUT_DIR / "geometry_verification.png"), dpi=150, bbox_inches="tight")
        plt.close(geo_fig)

    print("\n" + "=" * 55)
    print("RESULTS:")
    print(f"  Best match:  {best['name']}")
    print(f"  Matches:     {best['n_matches']}")
    print(f"  Inliers:     {best['n_inliers']} (after RANSAC)")
    print(f"  Confidence:  {best['inlier_ratio']:.1%}")
    print("\nOutput files saved to outputs/:")
    print("  localization_result.png")
    print("  feature_matches.png")
    print("  geometry_verification.png")
    print("=" * 55)


def run_real_demo():
    """Run with real photos from data/ folder."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        print(f"No images found in {DB_DIR}")
        print("Add some photos and try again, or run: python demo.py --synthetic")
        return

    query_files = list(QUERY_DIR.glob("*.jpg")) + list(QUERY_DIR.glob("*.png")) if QUERY_DIR.exists() else []

    if not query_files:
        print(f"No query image found in {QUERY_DIR}")
        print("Add a query photo or run: python demo.py --synthetic")
        return

    print("=" * 55)
    print("   VISUAL LOCALIZATION — REAL PHOTOS")
    print("=" * 55)

    matcher  = SIFTMatcher(max_keypoints=5000)
    database = ImageDatabase(matcher)
    database.add_from_folder(str(DB_DIR))

    localizer   = VisualLocalizer(database)
    query_image = cv2.imread(str(query_files[0]))

    print(f"Query image: {query_files[0].name}")
    results = localizer.localize(query_image, top_k=3)

    best = results[0]
    localizer.visualize_result(
        query_image, best,
        save_path=str(OUTPUT_DIR / "localization_result.png")
    )
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true",
                        help="Run with synthetic images (no photos needed)")
    args = parser.parse_args()

    if args.synthetic or not (DB_DIR.exists() and any(DB_DIR.iterdir())):
        run_synthetic_demo()
    else:
        run_real_demo()
