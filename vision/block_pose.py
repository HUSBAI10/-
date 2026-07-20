"""Block detection result data structure."""

from dataclasses import dataclass


@dataclass
class BlockPose:
    """Stores the detected pose of a single Tetris block.

    Attributes:
        type: Block shape type -- one of BI, J, M, O, T, Z, UNKNOWN.
        center_pixel: Image pixel coordinates (u, v).
        center_xyz: Camera-frame 3D coordinates in metres (x, y, z),
                    or None if deprojection failed.
        angle: Orientation angle in degrees from minAreaRect.
        confidence: Recognition confidence from 0.0 to 1.0.
    """

    type: str
    center_pixel: tuple[int, int]
    center_xyz: tuple[float, float, float] | None
    angle: float
    confidence: float = 1.0
