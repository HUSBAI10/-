"""
Pick-and-place orchestrator for the Tetris board.

Takes a camera frame, detects blocks and the board grid, then produces
pick and place poses in robot base coordinates.

For now hand_eye_transform is a placeholder — replace with the real
calibration matrix once available.
"""

import numpy as np

from vision.hsv_detector import HsvDetector
from vision.board_detector import BoardDetector
from orchestrate.planner import best_placement

# Placeholder: identity transform (camera == robot base).
# Replace with the real 4x4 hand-eye matrix once calibrated.
_IDENTITY = np.eye(4, dtype=np.float32)


class PickPlaceOrchestrator:
    """Top-level orchestrator: camera → pick_pose + place_pose."""

    def __init__(
        self,
        hsv_detector: HsvDetector,
        board_detector: BoardDetector,
        hand_eye_matrix: np.ndarray = _IDENTITY,
        pick_z_offset: float = 0.015,   # height above block centre to grip
        place_z_bottom: float = 0.003,  # height above slot floor to place
    ) -> None:
        """
        Args:
            hsv_detector: Already-configured HsvDetector instance.
            board_detector: Already-configured BoardDetector instance.
            hand_eye_matrix: 4×4 camera→robot transform.
            pick_z_offset: Gripper clearance above block top (m).
            place_z_bottom: Gripper clearance above board floor (m).
        """
        self.hsv = hsv_detector
        self.board = board_detector
        self.T = np.asarray(hand_eye_matrix, dtype=np.float32)
        self.pick_z_offset = pick_z_offset
        self.place_z_bottom = place_z_bottom

        # Accumulated occupancy grid (local copy)
        self.grid = np.zeros((10, 15), dtype=np.uint8)

    def reset(self) -> None:
        """Clear the accumulated grid (new game)."""
        self.grid.fill(0)

    def step(self, bgr, depth_frame, intrinsics) -> dict | None:
        """Run one pick-and-place decision cycle.

        Args:
            bgr: BGR image from observation position.
            depth_frame: RealSense depth frame.
            intrinsics: RealSense video stream intrinsics.

        Returns:
            dict with keys pick_pose, place_pose (both (x,y,z,yaw)
            in robot coordinates), piece_type, and debug info,
            or None if no valid placement was found.
        """
        # 1 — detect blocks on the table (pick candidates)
        detections = self.hsv.detect(
            bgr, depth_frame=depth_frame, intrinsics=intrinsics
        )
        if not detections:
            print("[PickPlace] No blocks detected")
            return None

        # Use the highest-confidence block as the pick target
        best_det = detections[0]
        piece_type = best_det["shape"]
        pick_xyz = best_det["center_xyz"]
        if pick_xyz is None:
            print("[PickPlace] No depth at pick location")
            return None

        # 2 — sample the board occupancy grid
        self.grid = self.board.sample_grid(bgr)

        # 3 — find best placement
        placement = best_placement(piece_type, self.grid)
        if placement is None:
            print(f"[PickPlace] No legal placement for {piece_type}")
            return None

        # 4 — map grid position back to image → camera coords → robot coords
        centre_r, centre_c = placement.centre_cell
        img_pt = self.board.cell_to_image(
            int(round(centre_r)), int(round(centre_c)),
            placement.yaw_deg,
        )
        if img_pt is None:
            print("[PickPlace] Board not calibrated")
            return None
        img_x, img_y, yaw = img_pt

        # Deproject the target pixel to get camera-frame XYZ
        try:
            import pyrealsense2 as rs
            depth_m = depth_frame.get_distance(int(img_x), int(img_y))
            if depth_m <= 0:
                print("[PickPlace] No depth at place location")
                return None
            cx, cy, cz = rs.rs2_deproject_pixel_to_point(
                intrinsics, [int(img_x), int(img_y)], depth_m
            )
            place_cam = np.array([cx, cy, cz, 1.0], dtype=np.float32)
        except Exception:
            print("[PickPlace] Deprojection failed for place location")
            return None

        # 5 — hand-eye transform
        place_robot = self.T @ place_cam
        # pick_xyz is already in camera coords
        pick_cam = np.array([
            pick_xyz[0], pick_xyz[1], pick_xyz[2], 1.0
        ], dtype=np.float32)
        pick_robot = self.T @ pick_cam

        # 6 — build poses (add offsets in Z for gripper clearance)
        pick_pose = (
            float(pick_robot[0]),
            float(pick_robot[1]),
            float(pick_robot[2]) + self.pick_z_offset,
            float(best_det["angle"]),   # yaw from minAreaRect
        )
        place_pose = (
            float(place_robot[0]),
            float(place_robot[1]),
            float(place_robot[2]) + self.place_z_bottom,
            float(yaw),
        )

        # 7 — tentatively update the local grid so the next call
        #     sees the newly placed block
        for (r, c) in placement.cells:
            if 0 <= r < 10 and 0 <= c < 15:
                self.grid[r, c] = 1

        return {
            "piece_type": piece_type,
            "pick_pose": pick_pose,
            "place_pose": place_pose,
            "placement": placement,
            "grid": self.grid.copy(),
            "detection_score": best_det["match_score"],
        }
