"""
HSV colour-keyed template detector for Tetris blocks.

Each of the 6 block types has a unique colour. We define one (or two,
for hues that wrap the 0/179 boundary) HSV ranges per type, extract a
reference contour from a template photo, then at runtime segment each
frame with the 6 HSV masks and match contours against the reference
via cv2.matchShapes.
"""

from pathlib import Path
import cv2
import numpy as np

# -- per-type HSV configuration ---------------------------------------
# OpenCV HSV: H in [0..179], S in [0..255], V in [0..255]
# "lower2"/"upper2" are optional second ranges for hues that wrap
# the red boundary (e.g. brown covering 0-15 *and* 160-179).
BLOCK_DEFS: list[dict] = [
    {
        "shape": "BI",
        "lower": (0, 40, 25),
        "upper": (15, 255, 130),
        "lower2": (160, 40, 25),
        "upper2": (179, 255, 130),
    },
    {
        "shape": "J",
        "lower": (22, 120, 150),
        "upper": (35, 255, 255),
    },
    {
        "shape": "M",
        "lower": (95, 120, 60),
        "upper": (128, 255, 230),
    },
    {
        "shape": "O",
        "lower": (130, 80, 60),
        "upper": (158, 255, 230),
    },
    {
        "shape": "T",
        "lower": (155, 50, 140),
        "upper": (178, 210, 255),
    },
    {
        "shape": "Z",
        "lower": (38, 120, 60),
        "upper": (78, 255, 230),
    },
]

# Morphology kernel used for both template extraction and detection
_MORPH_KERNEL = np.ones((5, 5), np.uint8)


class HsvDetector:
    """HSV-template detector for 6 Tetris block types."""

    def __init__(
        self,
        template_dir: str = "templates",
        min_area: int = 800,
        match_threshold: float = 0.25,
        tuning: bool = False,
    ) -> None:
        """
        Args:
            template_dir: Directory containing BI.jpg .. Z.jpg template photos.
            min_area: Minimum contour area in px^2 to consider.
            match_threshold: Max matchShapes score (lower = stricter).
            tuning: If True, show trackbar windows for each colour channel.
        """
        self.template_dir = Path(template_dir)
        self.min_area = min_area
        self.match_threshold = match_threshold

        # Load reference contours from template photos
        self.templates: dict[str, np.ndarray] = {}
        for d in BLOCK_DEFS:
            ref = self._extract_template_contour(d)
            if ref is not None:
                self.templates[d["shape"]] = ref

        if tuning:
            self._setup_trackbars()

    # -- mask helpers --------------------------------------------------

    @staticmethod
    def _make_mask(hsv: np.ndarray, d: dict) -> np.ndarray:
        """Build a binary mask from one or two HSV ranges.

        Uses ``lower``/``upper`` always, and additionally ``lower2``/
        ``upper2`` if present (for hues that wrap 180).
        """
        mask = cv2.inRange(hsv, np.array(d["lower"]), np.array(d["upper"]))
        if "lower2" in d:
            mask2 = cv2.inRange(hsv, np.array(d["lower2"]), np.array(d["upper2"]))
            mask = cv2.bitwise_or(mask, mask2)
        return mask

    # -- template loading ----------------------------------------------

    def _extract_template_contour(self, d: dict) -> np.ndarray | None:
        """Load a template photo and extract the largest contour."""
        shape = d["shape"]
        for ext in (".jpg", ".png", ".JPG", ".PNG"):
            path = self.template_dir / f"{shape}{ext}"
            if path.exists():
                break
        else:
            print(f"[HsvDetector] WARNING: template not found for {shape}")
            return None

        img = cv2.imread(str(path))
        if img is None:
            print(f"[HsvDetector] WARNING: cannot read {path}")
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = self._make_mask(hsv, d)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_KERNEL)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"[HsvDetector] WARNING: no contour found in template {shape}")
            return None

        best = max(contours, key=cv2.contourArea)
        print(f"[HsvDetector] Loaded template {shape}  contour_area={cv2.contourArea(best):.0f}")
        return best

    # -- detection -----------------------------------------------------

    def detect(
        self, bgr: np.ndarray, depth_frame=None, intrinsics=None
    ) -> list[dict]:
        """Run detection on a BGR frame.

        Args:
            bgr: BGR image (H, W, 3).
            depth_frame: Optional RealSense depth_frame for deprojection.
            intrinsics: Optional RealSense intrinsics for deprojection.

        Returns:
            List of dicts with keys: shape, center_xy, center_xyz,
            angle, contour, match_score.
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        candidates: list[dict] = []

        for d in BLOCK_DEFS:
            shape = d["shape"]
            if shape not in self.templates:
                continue

            # Get current ranges (from trackbars if tuning, else defaults)
            cur = dict(d)
            if hasattr(self, "_trackbar_windows") and shape in self._trackbar_windows:
                cur["lower"], cur["upper"] = self._read_trackbars(shape, d)
                if "lower2" in d:
                    cur["lower2"], cur["upper2"] = self._read_trackbars2(shape, d)

            mask = self._make_mask(hsv, cur)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_KERNEL)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < self.min_area:
                    continue

                score = cv2.matchShapes(
                    cnt, self.templates[shape], cv2.CONTOURS_MATCH_I1, 0
                )
                if score > self.match_threshold:
                    continue

                M = cv2.moments(cnt)
                if M["m00"] == 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                # Orientation
                rect = cv2.minAreaRect(cnt)
                (rw, rh), angle = rect[1], rect[2]
                if rw < rh:
                    angle += 90

                # 3D deprojection
                xyz = None
                if depth_frame is not None and intrinsics is not None:
                    try:
                        import pyrealsense2 as rs
                        depth_m = depth_frame.get_distance(cx, cy)
                        if depth_m > 0:
                            x, y, z_val = rs.rs2_deproject_pixel_to_point(
                                intrinsics, [cx, cy], depth_m
                            )
                            xyz = (float(x), float(y), float(z_val))
                    except Exception:
                        pass

                candidates.append({
                    "shape": shape,
                    "center_xy": (cx, cy),
                    "center_xyz": xyz,
                    "angle": angle,
                    "contour": cnt,
                    "match_score": score,
                    "bbox": cv2.boundingRect(cnt),
                })

        # Dedup: best matches first, suppress IoU > 0.3 overlaps
        candidates.sort(key=lambda c: c["match_score"])
        accepted: list[dict] = []
        for c in candidates:
            if any(self._iou(c["bbox"], a["bbox"]) > 0.3 for a in accepted):
                continue
            accepted.append(c)

        return accepted

    # -- trackbar tuning -----------------------------------------------

    def _setup_trackbars(self) -> None:
        """Create one tuning window per colour with H/S/V trackbars.

        Colours that need a second wrap-around range get two rows of
        H_lo/H_hi trackbars (e.g. H1_lo/H1_hi + H2_lo/H2_hi).
        """
        self._trackbar_windows: dict[str, str] = {}
        for d in BLOCK_DEFS:
            shape = d["shape"]
            win = f"Tune {shape}"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 480, 280)

            has_dual = "lower2" in d

            cv2.createTrackbar("H_lo", win, d["lower"][0], 179, lambda v: None)
            cv2.createTrackbar("H_hi", win, d["upper"][0], 179, lambda v: None)
            cv2.createTrackbar("S_lo", win, d["lower"][1], 255, lambda v: None)
            cv2.createTrackbar("S_hi", win, d["upper"][1], 255, lambda v: None)
            cv2.createTrackbar("V_lo", win, d["lower"][2], 255, lambda v: None)
            cv2.createTrackbar("V_hi", win, d["upper"][2], 255, lambda v: None)

            if has_dual:
                cv2.createTrackbar("H2_lo", win, d["lower2"][0], 179, lambda v: None)
                cv2.createTrackbar("H2_hi", win, d["upper2"][0], 179, lambda v: None)
                cv2.createTrackbar("S2_lo", win, d["lower2"][1], 255, lambda v: None)
                cv2.createTrackbar("S2_hi", win, d["upper2"][1], 255, lambda v: None)
                cv2.createTrackbar("V2_lo", win, d["lower2"][2], 255, lambda v: None)
                cv2.createTrackbar("V2_hi", win, d["upper2"][2], 255, lambda v: None)

            self._trackbar_windows[shape] = win

    def _read_trackbars(self, shape: str, d: dict) -> tuple[tuple, tuple]:
        win = self._trackbar_windows[shape]
        lower = (
            cv2.getTrackbarPos("H_lo", win),
            cv2.getTrackbarPos("S_lo", win),
            cv2.getTrackbarPos("V_lo", win),
        )
        upper = (
            cv2.getTrackbarPos("H_hi", win),
            cv2.getTrackbarPos("S_hi", win),
            cv2.getTrackbarPos("V_hi", win),
        )
        return lower, upper

    def _read_trackbars2(self, shape: str, d: dict) -> tuple[tuple, tuple]:
        win = self._trackbar_windows[shape]
        lower2 = (
            cv2.getTrackbarPos("H2_lo", win),
            cv2.getTrackbarPos("S2_lo", win),
            cv2.getTrackbarPos("V2_lo", win),
        )
        upper2 = (
            cv2.getTrackbarPos("H2_hi", win),
            cv2.getTrackbarPos("S2_hi", win),
            cv2.getTrackbarPos("V2_hi", win),
        )
        return lower2, upper2

    # -- utilities -----------------------------------------------------

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        """Intersection-over-Union of two bounding rects (x, y, w, h)."""
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix = max(ax, bx)
        iy = max(ay, by)
        iw = min(ax + aw, bx + bw) - ix
        ih = min(ay + ah, by + bh) - iy
        if iw <= 0 or ih <= 0:
            return 0.0
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0
