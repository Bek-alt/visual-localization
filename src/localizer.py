"""
localizer.py — Core visual localization system.

Given a database of images with known locations,
and a query image taken from an unknown location,
find the best matching database image → estimate where query was taken.

This is exactly what Microsoft Spatial AI Lab works on for HoloLens.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from tqdm import tqdm

from feature_matching import SIFTMatcher, ORBMatcher, visualize_matches
from geometry import GeometryEstimator, visualize_geometry


class ImageDatabase:
    """
    Stores a collection of images with pre-computed features.
    In a real system this could be thousands of images of a building/city.
    """

    def __init__(self, matcher=None):
        self.matcher = matcher or SIFTMatcher()
        self.images = []        # raw images
        self.keypoints = []     # keypoints per image
        self.descriptors = []   # descriptors per image
        self.names = []         # image names/labels
        self.locations = []     # optional (x,y) location tags

    def add_image(self, image: np.ndarray, name: str, location=None):
        """Add an image to the database and compute its features."""
        kp, desc = self.matcher.detect_and_describe(image)
        self.images.append(image)
        self.keypoints.append(kp)
        self.descriptors.append(desc)
        self.names.append(name)
        self.locations.append(location)
        print(f"  Added '{name}' — {len(kp)} keypoints detected")

    def add_from_folder(self, folder: str, extensions=(".jpg", ".jpeg", ".png")):
        """Load all images from a folder into the database."""
        folder = Path(folder)
        image_files = [f for f in sorted(folder.iterdir())
                       if f.suffix.lower() in extensions]

        if not image_files:
            print(f"No images found in {folder}")
            return

        print(f"\nBuilding database from {len(image_files)} images in {folder}...")
        for f in image_files:
            img = cv2.imread(str(f))
            if img is not None:
                self.add_image(img, f.name)
            else:
                print(f"  Warning: could not read {f.name}")

        print(f"Database built: {len(self.images)} images\n")

    def size(self):
        return len(self.images)


class VisualLocalizer:
    """
    Main localization system.

    For each query image:
    1. Extract features
    2. Match against all database images
    3. Rank by number of inlier matches (after RANSAC)
    4. Return the best match = estimated location
    """

    def __init__(self, database: ImageDatabase, use_geometry=True):
        self.db = database
        self.matcher = database.matcher
        self.geometry = GeometryEstimator()
        self.use_geometry = use_geometry  # if False, just use match count (faster)

    def localize(self, query_image: np.ndarray, top_k=3, verbose=True):
        """
        Localize a query image against the database.

        Args:
            query_image: the image to localize
            top_k: how many best matches to return
            verbose: print progress

        Returns:
            results: list of dicts sorted by match quality (best first)
        """
        if self.db.size() == 0:
            raise RuntimeError("Database is empty. Add images first.")

        q_kp, q_desc = self.matcher.detect_and_describe(query_image)

        if verbose:
            print(f"\nQuery image: {len(q_kp)} keypoints detected")
            print(f"Searching database of {self.db.size()} images...")

        results = []

        for i in range(self.db.size()):
            db_kp   = self.db.keypoints[i]
            db_desc = self.db.descriptors[i]
            db_img  = self.db.images[i]
            db_name = self.db.names[i]

            # Match query against this database image
            good_matches = self.matcher.match(q_desc, db_desc)

            if len(good_matches) < 4:
                results.append({
                    "rank": None, "db_index": i, "name": db_name,
                    "n_matches": len(good_matches), "n_inliers": 0,
                    "inlier_ratio": 0.0, "H": None, "mask": None,
                    "score": 0.0, "q_kp": q_kp, "db_kp": db_kp,
                    "matches": good_matches
                })
                continue

            # Extract matched point coordinates
            pts_q  = np.float32([q_kp[m.queryIdx].pt for m in good_matches])
            pts_db = np.float32([db_kp[m.trainIdx].pt for m in good_matches])

            # Geometric verification with RANSAC
            if self.use_geometry and len(good_matches) >= 4:
                H, mask, n_inliers = self.geometry.estimate_homography(pts_q, pts_db)
                inlier_ratio = n_inliers / len(good_matches) if good_matches else 0
                score = n_inliers  # rank by inlier count
            else:
                H, mask, n_inliers = None, None, len(good_matches)
                inlier_ratio = 1.0
                score = len(good_matches)

            results.append({
                "db_index": i,
                "name": db_name,
                "n_matches": len(good_matches),
                "n_inliers": n_inliers,
                "inlier_ratio": inlier_ratio,
                "H": H,
                "mask": mask,
                "score": score,
                "q_kp": q_kp,
                "db_kp": db_kp,
                "matches": good_matches,
                "pts_q": pts_q,
                "pts_db": pts_db,
            })

        # Sort by score (highest inliers = best match)
        results = sorted(results, key=lambda x: x["score"], reverse=True)
        for i, r in enumerate(results):
            r["rank"] = i + 1

        if verbose:
            print(f"\n{'Rank':<6} {'Image':<30} {'Matches':<10} {'Inliers':<10} {'Ratio':<8}")
            print("-" * 65)
            for r in results[:top_k]:
                print(f"#{r['rank']:<5} {r['name']:<30} {r['n_matches']:<10} "
                      f"{r['n_inliers']:<10} {r['inlier_ratio']:.1%}")

        return results[:top_k]

    def visualize_result(self, query_image, result, save_path=None):
        """
        Create a full visualization of the localization result.
        Shows: query image, best match, feature matches, geometry.
        """
        db_img = self.db.images[result["db_index"]]

        fig = plt.figure(figsize=(18, 10))
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

        # ── Top row: query and best match ──
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB))
        ax1.set_title("Query Image\n(unknown location)", fontsize=12)
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(cv2.cvtColor(db_img, cv2.COLOR_BGR2RGB))
        ax2.set_title(f"Best Match: {result['name']}\n"
                      f"Inliers: {result['n_inliers']} | "
                      f"Ratio: {result['inlier_ratio']:.1%}", fontsize=12)
        ax2.axis("off")

        # ── Score bar ──
        ax3 = fig.add_subplot(gs[0, 2])
        confidence = min(result["inlier_ratio"] * 100, 100)
        color = "green" if confidence > 50 else "orange" if confidence > 25 else "red"
        ax3.barh(["Confidence"], [confidence], color=color, height=0.4)
        ax3.set_xlim(0, 100)
        ax3.set_xlabel("Match Confidence (%)")
        ax3.set_title(f"Localization Score\n{confidence:.1f}%", fontsize=12)
        ax3.axvline(50, color="gray", linestyle="--", alpha=0.5)

        # ── Bottom row: feature matches ──
        ax4 = fig.add_subplot(gs[1, :])
        matches_to_draw = result["matches"][:100]
        mask_list = result["mask"][:len(matches_to_draw)].astype(int).tolist() if result["mask"] is not None else None
        draw_params = dict(
            matchColor=(0, 255, 0),
            singlePointColor=(100, 100, 255),
            matchesMask=mask_list,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        match_img = cv2.drawMatches(
            query_image, result["q_kp"],
            db_img, result["db_kp"],
            matches_to_draw, None, **draw_params
        )
        ax4.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
        ax4.set_title(f"Feature Matches (green=inliers, {result['n_inliers']} shown)", fontsize=12)
        ax4.axis("off")

        fig.suptitle("Visual Localization Result", fontsize=15, fontweight="bold")

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved → {save_path}")

        return fig
