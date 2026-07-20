"""Minimal Intel RealSense D405 RGB-D camera adapter."""

from dataclasses import dataclass

import numpy as np
import pyrealsense2 as rs


@dataclass(frozen=True)
class CameraFrame:
    color: np.ndarray
    depth: np.ndarray
    depth_frame: rs.depth_frame
    intrinsics: rs.intrinsics


class RealSenseD405:
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.align = rs.align(rs.stream.color)

    def start(self) -> None:
        self.pipeline.start(self.config)

    def stop(self) -> None:
        self.pipeline.stop()

    def get_frame(self) -> CameraFrame | None:
        frames = self.pipeline.wait_for_frames()
        aligned = self.align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None
        profile = depth_frame.profile.as_video_stream_profile()
        return CameraFrame(
            color=np.asanyarray(color_frame.get_data()),
            depth=np.asanyarray(depth_frame.get_data()),
            depth_frame=depth_frame,
            intrinsics=profile.intrinsics,
        )

    @staticmethod
    def deproject_pixel(frame: CameraFrame, u: int, v: int) -> tuple[float, float, float] | None:
        """Return camera-frame (X, Y, Z) in metres for a color pixel."""
        if not (0 <= u < frame.color.shape[1] and 0 <= v < frame.color.shape[0]):
            return None
        depth_m = frame.depth_frame.get_distance(u, v)
        if depth_m <= 0:
            return None
        x, y, z = rs.rs2_deproject_pixel_to_point(frame.intrinsics, [u, v], depth_m)
        return float(x), float(y), float(z)
