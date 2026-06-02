"""
geometry.py — Estimate camera geometry from matched keypoints.

This is the mathematical core of visual localization:

1. Homography Matrix H (3x3)
   Maps points from one image plane to another.
   Used when the scene is planar OR camera only rotates.

2. Fundamental Matrix F (3x3)
   Encodes the epipolar geometry between two views.
   Used for general 3D scenes with camera translation.

3. Essential Matrix E (3x3)
   Like F but uses calibrated camera (known intrinsics).
   Can be decomposed into rotation R and translation t.

4. RANSAC
   Robustly estimates these matrices despite wrong matches (outliers).
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch


class GeometryEstimator:
    """Estimates geometric relationships between two images."""

    def __init__(self, ransac_threshold=5.0, confidence=0.995):
        """
        Args:
            ransac_threshold: max pixel error for a match to be an inlier
            confidence: probability that RANSAC finds the correct solution
        """
        self.ransac_threshold = ransac_threshold
        self.confidence = confidence

    def estimate_homography(self, pts1: np.ndarray, pts2: np.ndarray):
        """
        Estimate homography matrix H such that:
            p2 = H @ p1  (in homogeneous coordinates)

        Uses RANSAC to handle outlier matches.

        Math:
        - Requires minimum 4 point correspondences
        - Solved via DLT (Direct Linear Transform)
        - RANSAC iterates to find the largest inlier set

        Returns:
            H: (3,3) homography matrix, or None if estimation fails
            mask: boolean array — True for inlier matches
            n_inliers: number of inlier matches
        """
        if len(pts1) < 4:
            return None, None, 0

        H, mask = cv2.findHomography(
            pts1, pts2,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            confidence=self.confidence
        )

        if mask is None:
            return None, None, 0

        n_inliers = int(mask.sum())
        return H, mask.ravel().astype(bool), n_inliers

    def estimate_fundamental(self, pts1: np.ndarray, pts2: np.ndarray):
        """
        Estimate Fundamental Matrix F such that:
            p2.T @ F @ p1 = 0  (epipolar constraint)

        This works for general 3D scenes (not just planar).

        Returns:
            F: (3,3) fundamental matrix
            mask: inlier boolean array
            n_inliers: number of inliers
        """
        if len(pts1) < 8:
            return None, None, 0

        F, mask = cv2.findFundamentalMat(
            pts1, pts2,
            method=cv2.FM_RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            confidence=self.confidence
        )

        if mask is None or F is None:
            return None, None, 0

        n_inliers = int(mask.sum())
        return F, mask.ravel().astype(bool), n_inliers

    def decompose_homography(self, H: np.ndarray, K: np.ndarray):
        """
        Decompose homography into rotation and translation.

        H = K @ [R | t] @ K_inv

        Args:
            H: homography matrix
            K: camera intrinsic matrix (3x3)

        Returns:
            rotations: list of possible rotation matrices
            translations: list of possible translation vectors
        """
        num, Rs, Ts, Ns = cv2.decomposeHomographyMat(H, K)
        return Rs, Ts

    def compute_match_quality(self, pts1, pts2, H, mask):
        """
        Compute reprojection error for inlier matches.
        Lower = better geometric consistency.
        """
        if H is None or mask is None or mask.sum() == 0:
            return float("inf")

        inlier_pts1 = pts1[mask]
        inlier_pts2 = pts2[mask]

        # Project pts1 through H and compare to pts2
        pts1_h = np.hstack([inlier_pts1, np.ones((len(inlier_pts1), 1))])
        projected = (H @ pts1_h.T).T
        projected /= projected[:, 2:3]  # normalize homogeneous coords
        projected_2d = projected[:, :2]

        errors = np.linalg.norm(projected_2d - inlier_pts2, axis=1)
        return float(errors.mean())


def warp_image(img1: np.ndarray, img2: np.ndarray, H: np.ndarray):
    """
    Warp img1 onto img2's plane using homography H.
    Creates a panorama-like composite showing alignment quality.
    """
    h, w = img2.shape[:2]
    warped = cv2.warpPerspective(img1, H, (w * 2, h))
    composite = warped.copy()
    composite[:h, :w] = img2
    return composite


def visualize_geometry(img1, img2, pts1, pts2, mask, title="Geometric Verification"):
    """
    Show inlier matches (green) vs outlier matches (red).
    Inliers = matches consistent with the estimated geometry.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

    axes[0].imshow(img1_rgb)
    axes[0].set_title("Image 1")
    axes[0].axis("off")

    axes[1].imshow(img2_rgb)
    axes[1].set_title("Image 2")
    axes[1].axis("off")

    # Draw connections between matched points
    n_show = min(80, len(pts1))
    for i in range(n_show):
        color = "lime" if mask is not None and mask[i] else "red"
        alpha = 0.8 if mask is not None and mask[i] else 0.3

        con = ConnectionPatch(
            xyA=pts1[i], coordsA=axes[0].transData,
            xyB=pts2[i], coordsB=axes[1].transData,
            color=color, alpha=alpha, linewidth=0.8
        )
        fig.add_artist(con)

        axes[0].plot(*pts1[i], "o", color=color, markersize=3, alpha=alpha)
        axes[1].plot(*pts2[i], "o", color=color, markersize=3, alpha=alpha)

    n_inliers = int(mask.sum()) if mask is not None else 0
    fig.suptitle(f"{title}\nGreen=inliers ({n_inliers}), Red=outliers ({len(pts1)-n_inliers})",
                 fontsize=13)
    plt.tight_layout()
    return fig


# ── Quick test ──
if __name__ == "__main__":
    print("Testing geometry estimation...")

    # Simulate matched points with some outliers
    np.random.seed(42)
    N = 100

    # True homography
    H_true = np.array([[1.2, 0.1, 50],
                        [0.0, 1.1, 30],
                        [0.0, 0.0,  1]], dtype=np.float64)

    pts1 = np.random.uniform(100, 500, (N, 2)).astype(np.float32)
    pts1_h = np.hstack([pts1, np.ones((N, 1))])
    pts2_h = (H_true @ pts1_h.T).T
    pts2 = (pts2_h[:, :2] / pts2_h[:, 2:3]).astype(np.float32)

    # Add 20% outliers
    n_outliers = N // 5
    pts2[:n_outliers] += np.random.uniform(-200, 200, (n_outliers, 2)).astype(np.float32)

    estimator = GeometryEstimator()
    H_est, mask, n_inliers = estimator.estimate_homography(pts1, pts2)

    print(f"Total matches:  {N}")
    print(f"Inliers found:  {n_inliers}")
    print(f"Inlier ratio:   {n_inliers/N:.1%}")

    if H_est is not None:
        err = estimator.compute_match_quality(pts1, pts2, H_est, mask)
        print(f"Reprojection error: {err:.3f} px")
        print("Geometry estimation: OK")
