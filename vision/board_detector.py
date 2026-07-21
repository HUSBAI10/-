"""
Board area detector for the 15x10 Tetris slot.

Finds the light-coloured rectangular slot in the camera frame,
applies a perspective warp to obtain a top-down orthographic view,
then samples a 15-column x 10-row grid to determine which cells
are occupied (=colourful block) vs empty (=light board colour).
"""

import cv2
import numpy as np

# -- board HSV range (light wood / near-white) -----------------------
BOARD_LOWER = (8, 0, 90)
BOARD_UPPER = (45, 70, 255)

# Grid dimensions
GRID_COLS = 15  # width
GRID_ROWS = 10  # height
SAMPLE_WINDOW = 0.3  # fraction of cell size to sample at centre

# Morphology kernel
_MORPH_KERNEL = np.ones((7, 7), np.uint8)


class BoardDetector:
    """Detects the rectangular slot and samples its occupancy grid."""

    def __init__(
        self,
        board_lower: tuple = BOARD_LOWER,
        board_upper: tuple = BOARD_UPPER,
        grid_cols: int = GRID_COLS,
        grid_rows: int = GRID_ROWS,
        min_board_area: int = 5000,
    ) -> None:
        self.board_lower = np.array(board_lower)
        self.board_upper = np.array(board_upper)
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.min_board_area = min_board_area

        # Cached perspective transform (computed once, reused per frame
        # as long as the board doesn't move)
        self._M: np.ndarray | None = None          # warp matrix
        self._M_inv: np.ndarray | None = None      # inverse
        self._src_corners: np.ndarray | None = None  # 4 corners in image
        self._warp_size: tuple[int, int] | None = None

    # -- board detection -------------------------------------------------

    def find_board(
        self, bgr: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Locate the rectangular slot and return its four corners.

        Args:
            bgr: BGR camera image.

        Returns:
            (corners, mask) where corners is a (4, 2) float32 array
            of corner points ordered top-left → top-right →
            bottom-right → bottom-left, or (None, None).
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.board_lower, self.board_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_KERNEL)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, mask

        # Pick largest contour
        best = max(contours, key=cv2.contourArea)
        if cv2.contourArea(best) < self.min_board_area:
            return None, mask

        # Approximate polygon
        peri = cv2.arcLength(best, True)
        approx = cv2.approxPolyDP(best, 0.02 * peri, True)

        if len(approx) != 4:
            # Fall back to min-area rect
            rect = cv2.minAreaRect(best)
            approx = cv2.boxPoints(rect)

        corners = self._order_corners(approx.reshape(-1, 2).astype(np.float32))
        return corners, mask

    # -- perspective warp -----------------------------------------------

    def calibrate(
        self, bgr: np.ndarray, out_width: int = 300
    ) -> bool:
        """Compute and cache the perspective transform from one frame.

        Call once when the board position is known/fixed.
        Returns True on success.
        """
        corners, _ = self.find_board(bgr)
        if corners is None:
            print("[BoardDetector] calibrate: board not found")
            return False

        self._src_corners = corners
        aspect = self.grid_cols / self.grid_rows  # 15/10 = 1.5
        out_height = int(out_width / aspect)
        self._warp_size = (out_width, out_height)

        dst = np.array([
            [0, 0],
            [out_width - 1, 0],
            [out_width - 1, out_height - 1],
            [0, out_height - 1],
        ], dtype=np.float32)

        self._M = cv2.getPerspectiveTransform(corners, dst)
        self._M_inv = cv2.getPerspectiveTransform(dst, corners)
        print(f"[BoardDetector] calibrated  warp_size={self._warp_size}")
        return True

    def warp(self, bgr: np.ndarray) -> np.ndarray | None:
        """Return a top-down orthographic view of the board region."""
        if self._M is None or self._warp_size is None:
            return None
        return cv2.warpPerspective(bgr, self._M, self._warp_size)

    # -- grid sampling --------------------------------------------------

    def sample_grid(self, bgr: np.ndarray) -> np.ndarray:
        """Sample the occupancy grid from a frame.

        Returns a (grid_rows x grid_cols) uint8 ndarray:
            0 = empty (light board), 1 = occupied (colourful block).
        Also caches warp transform if not already done.
        """
        # Ensure calibration
        if self._M is None:
            if not self.calibrate(bgr):
                return np.zeros((self.grid_rows, self.grid_cols), dtype=np.uint8)

        warped = self.warp(bgr)
        if warped is None:
            return np.zeros((self.grid_rows, self.grid_cols), dtype=np.uint8)
        hsv_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)

        cell_h = self._warp_size[1] / self.grid_rows
        cell_w = self._warp_size[0] / self.grid_cols

        grid = np.zeros((self.grid_rows, self.grid_cols), dtype=np.uint8)

        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                # Sample a window around the cell centre
                cy = int((row + 0.5) * cell_h)
                cx = int((col + 0.5) * cell_w)
                half_h = max(1, int(cell_h * SAMPLE_WINDOW / 2))
                half_w = max(1, int(cell_w * SAMPLE_WINDOW / 2))

                patch = hsv_warped[
                    max(0, cy - half_h): min(hsv_warped.shape[0], cy + half_h),
                    max(0, cx - half_w): min(hsv_warped.shape[1], cx + half_w),
                ]

                if patch.size == 0:
                    continue

                # Each pixel votes: within board range → empty, else → occupied
                mask = cv2.inRange(patch, self.board_lower, self.board_upper)
                board_pixels = np.count_nonzero(mask)
                total = patch.shape[0] * patch.shape[1]
                # If > half the pixels look like "board", cell is empty
                if board_pixels / total < 0.5:
                    grid[row, col] = 1

        return grid

    # -- coordinate mapping ---------------------------------------------

    def cell_to_image(
        self, row: int, col: int, rotation_deg: float = 0.0
    ) -> tuple[float, float, float] | None:
        """Map a grid cell centre back to image coordinates.

        Args:
            row, col: grid cell indices.
            rotation_deg: yaw in degrees (0 = no rotation).

        Returns:
            (x_img, y_img, yaw_deg) or None if not calibrated.
        """
        if self._M_inv is None:
            return None

        cell_h = self._warp_size[1] / self.grid_rows
        cell_w = self._warp_size[0] / self.grid_cols
        warped_x = (col + 0.5) * cell_w
        warped_y = (row + 0.5) * cell_h

        pts = np.array([[[warped_x, warped_y]]], dtype=np.float32)
        img_pts = cv2.perspectiveTransform(pts, self._M_inv)
        return (float(img_pts[0, 0, 0]), float(img_pts[0, 0, 1]), rotation_deg)

    # -- util -----------------------------------------------------------

    @staticmethod
    def _order_corners(pts: np.ndarray) -> np.ndarray:
        """Order 4 points as TL → TR → BR → BL."""
        # Sort by x+y (top-left first) and x-y (top-right first)
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]   # TL
        rect[2] = pts[np.argmax(s)]   # BR
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # TR
        rect[3] = pts[np.argmax(diff)]  # BL
        return rect
