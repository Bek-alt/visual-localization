"""
feature_matching.py — Detect and match keypoints between images.

Two approaches:
1. Classical: SIFT (Scale-Invariant Feature Transform) — built into OpenCV
2. Deep Learning: SuperPoint + LightGlue (optional, better accuracy)

We start with SIFT — it's reliable, well-understood, and the math
behind it (Gaussian pyramids, gradient histograms) is directly relevant
to computer vision interviews.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class SIFTMatcher:
    """
    Classical feature matching using SIFT descriptors.

    SIFT works by:
    1. Building an image pyramid (multiple scales)
    2. Finding keypoints at local extrema in scale-space
    3. Computing a 128-dim descriptor (gradient histogram) per keypoint
    4. Matching descriptors using nearest-neighbor search
    """

    def __init__(self, max_keypoints=2000, ratio_threshold=0.75):
        """
        Args:
            max_keypoints: max number of keypoints to detect per image
            ratio_threshold: Lowe's ratio test threshold (0.7-0.8 typical)
                             Lower = fewer but more reliable matches
        """
        self.sift = cv2.SIFT_create(nfeatures=max_keypoints)
        self.ratio_threshold = ratio_threshold

        # FLANN matcher — fast approximate nearest neighbor search
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def detect_and_describe(self, image: np.ndarray):
        """
        Detect keypoints and compute SIFT descriptors.

        Returns:
            keypoints: list of cv2.KeyPoint objects (x, y, scale, angle)
            descriptors: (N, 128) float32 array — one 128-dim vector per keypoint
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        return keypoints, descriptors

    def match(self, desc1: np.ndarray, desc2: np.ndarray):
        """
        Match descriptors using Lowe's ratio test.

        Lowe's ratio test:
        For each keypoint in image 1, find the 2 nearest neighbors in image 2.
        Accept the match only if:
            distance_to_best / distance_to_second_best < threshold
        This filters out ambiguous matches.

        Returns:
            good_matches: list of reliable cv2.DMatch objects
        """
        if desc1 is None or desc2 is None:
            return []
        if len(desc1) < 2 or len(desc2) < 2:
            return []

        # k=2 returns the 2 nearest neighbors for each descriptor
        matches = self.matcher.knnMatch(desc1, desc2, k=2)

        # Apply Lowe's ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < self.ratio_threshold * n.distance:
                good_matches.append(m)

        return good_matches

    def match_images(self, img1: np.ndarray, img2: np.ndarray):
        """
        Full pipeline: detect → describe → match two images.

        Returns:
            kp1, kp2: keypoints for each image
            good_matches: filtered matches
            matched_pts1, matched_pts2: (N,2) arrays of matched point coordinates
        """
        kp1, desc1 = self.detect_and_describe(img1)
        kp2, desc2 = self.detect_and_describe(img2)
        good_matches = self.match(desc1, desc2)

        # Extract matched point coordinates
        if len(good_matches) >= 4:
            matched_pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
            matched_pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
        else:
            matched_pts1 = matched_pts2 = np.array([])

        return kp1, kp2, good_matches, matched_pts1, matched_pts2


class ORBMatcher:
    """
    Faster alternative: ORB (Oriented FAST and Rotated BRIEF).
    Binary descriptors — very fast, good for real-time on CPU.
    Less accurate than SIFT but much faster.
    """

    def __init__(self, max_keypoints=2000):
        self.orb = cv2.ORB_create(nfeatures=max_keypoints)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def match_images(self, img1: np.ndarray, img2: np.ndarray):
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        kp1, desc1 = self.orb.detectAndCompute(gray1, None)
        kp2, desc2 = self.orb.detectAndCompute(gray2, None)

        if desc1 is None or desc2 is None:
            return kp1, kp2, [], np.array([]), np.array([])

        matches = self.matcher.match(desc1, desc2)
        matches = sorted(matches, key=lambda x: x.distance)
        good_matches = matches[:500]  # keep best 500

        matched_pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        matched_pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

        return kp1, kp2, good_matches, matched_pts1, matched_pts2


def visualize_matches(img1, img2, kp1, kp2, matches, title="Feature Matches", max_draw=100):
    """
    Draw lines connecting matched keypoints between two images.
    Colors: green = good match, shown side by side.
    """
    draw_params = dict(
        matchColor=(0, 255, 0),       # green lines
        singlePointColor=(255, 0, 0), # blue unmatched
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    # Only draw a subset for clarity
    draw_matches = matches[:max_draw] if len(matches) > max_draw else matches

    result = cv2.drawMatches(img1, kp1, img2, kp2, draw_matches, None, **draw_params)
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(16, 6))
    plt.imshow(result_rgb)
    plt.title(f"{title} — {len(matches)} matches found")
    plt.axis("off")
    plt.tight_layout()
    return plt.gcf()


# ── Quick test ──
if __name__ == "__main__":
    import sys

    # Test with two sample images — pass paths as arguments
    # python feature_matching.py img1.jpg img2.jpg
    if len(sys.argv) == 3:
        img1 = cv2.imread(sys.argv[1])
        img2 = cv2.imread(sys.argv[2])
    else:
        # Create synthetic test images if no images provided
        print("No images provided — generating synthetic test images...")
        img1 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        img2 = img1.copy()
        # Add slight rotation
        M = cv2.getRotationMatrix2D((320, 240), 10, 1.0)
        img2 = cv2.warpAffine(img2, M, (640, 480))

    matcher = SIFTMatcher()
    kp1, kp2, matches, pts1, pts2 = matcher.match_images(img1, img2)

    print(f"Keypoints in image 1: {len(kp1)}")
    print(f"Keypoints in image 2: {len(kp2)}")
    print(f"Good matches found:   {len(matches)}")

    fig = visualize_matches(img1, img2, kp1, kp2, matches, "SIFT Feature Matching")
    plt.savefig("../outputs/feature_matches.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → outputs/feature_matches.png")
