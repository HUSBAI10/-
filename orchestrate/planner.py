"""
Placement planner for the 10-row x 15-col Tetris board.

Defines the 6 piece shapes, generates their 4 rotations, and searches
the occupancy grid for a legal placement using a greedy scoring function.
"""

from dataclasses import dataclass
import numpy as np

# -- grid dimensions ---------------------------------------------------
ROWS = 10  # height
COLS = 15  # width

# -- piece shape library -----------------------------------------------
# Each shape is a list of (r, c) offsets relative to the top-left
# corner of the bounding box.  r increases downward (row 9 = bottom).
PIECE_DEFS: dict[str, list[tuple[int, int]]] = {
    "BI": [(0, 0), (0, 1), (0, 2), (0, 3)],                      # 4×1
    "O":  [(0, 0), (0, 1), (1, 0), (1, 1)],                      # 2×2
    "T":  [(0, 0), (0, 1), (0, 2), (1, 1)],                      # 3格横+1格下
    "J":  [(0, 0), (1, 0), (1, 1), (1, 2)],                      # L形
    "Z":  [(0, 0), (0, 1), (1, 1), (1, 2)],                      # Z形
    "M":  [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)],              # 2×3 挖中间
}


def rotate_cells(
    cells: list[tuple[int, int]], times: int
) -> list[tuple[int, int]]:
    """Rotate a set of cell offsets clockwise by 90° * `times`.

    A clockwise rotation by 90° maps (r, c) → (c, w - 1 - r) where
    w is the original bounding-box width.  We apply this iteratively.
    """
    result = list(cells)
    for _ in range(times % 4):
        # Compute bounding box of current cells
        max_r = max(r for r, _ in result)
        max_c = max(c for _, c in result)
        h, w = max_r + 1, max_c + 1
        # Rotate 90° clockwise
        result = [(c, h - 1 - r) for (r, c) in result]
    return result


# Precomputed: all rotations for each piece type
ALL_ROTATIONS: dict[str, list[list[tuple[int, int]]]] = {}
for _name, _cells in PIECE_DEFS.items():
    seen: set[tuple] = set()
    rots: list[list[tuple[int, int]]] = []
    for rt in range(4):
        rotated = rotate_cells(_cells, rt)
        key = tuple(sorted(rotated))
        if key not in seen:
            seen.add(key)
            rots.append(rotated)
    ALL_ROTATIONS[_name] = rots


@dataclass(frozen=True)
class Placement:
    """A legal placement for a piece on the grid."""

    piece: str
    row: int       # top-left row of bounding box
    col: int       # top-left column of bounding box
    rotation: int  # which rotation variant (0-based index)
    cells: list[tuple[int, int]]  # absolute (r, c) on the grid

    @property
    def yaw_deg(self) -> float:
        """Claw yaw angle: 0° × rotation."""
        return -90.0 * self.rotation

    @property
    def centre_cell(self) -> tuple[float, float]:
        """Centre of mass of the piece in grid coordinates."""
        avg_r = sum(r for r, _ in self.cells) / len(self.cells)
        avg_c = sum(c for _, c in self.cells) / len(self.cells)
        return (avg_r, avg_c)


# -- search ------------------------------------------------------------


def find_placements(
    piece: str, grid: np.ndarray
) -> list[Placement]:
    """Find all legal placements for `piece` on the current grid.

    Args:
        piece: One of 'BI','O','T','J','Z','M'.
        grid: (ROWS × COLS) uint8, 0=empty 1=occupied.

    Returns:
        List of Placement objects, sorted best-first.
    """
    candidates: list[Placement] = []
    rotations = ALL_ROTATIONS.get(piece, [PIECE_DEFS.get(piece, [])])

    for ri, cells_offsets in enumerate(rotations):
        max_r = max(r for r, _ in cells_offsets)
        max_c = max(c for _, c in cells_offsets)

        for start_row in range(ROWS - max_r):
            for start_col in range(COLS - max_c):
                # Map to absolute grid positions
                absolute = [
                    (start_row + r, start_col + c)
                    for (r, c) in cells_offsets
                ]

                # Check all cells are within bounds and empty
                if all(
                    0 <= r < ROWS and 0 <= c < COLS and grid[r, c] == 0
                    for (r, c) in absolute
                ):
                    candidates.append(Placement(
                        piece=piece,
                        row=start_row,
                        col=start_col,
                        rotation=ri,
                        cells=absolute,
                    ))

    # Score and sort (highest score first)
    candidates.sort(key=lambda p: _score(p, grid), reverse=True)
    return candidates


def best_placement(piece: str, grid: np.ndarray) -> Placement | None:
    """Return the single best placement, or None."""
    placements = find_placements(piece, grid)
    return placements[0] if placements else None


# -- scoring -----------------------------------------------------------


def _score(p: Placement, grid: np.ndarray) -> float:
    """Greedy score: prefer bottom, prefer left, prefer tight fit.

    Components:
      - bottom_score:  row near the bottom (row 9) gets highest weight
      - left_score:    col near the left gets moderate weight
      - neighbour:     adjacent occupied cells are good (tight packing)
      - wall_bonus:    touching left or right wall
    """
    # ---- bottom score ----
    # Average row of the piece cells; closer to 9 is better
    avg_row = sum(r for r, _ in p.cells) / len(p.cells)
    bottom = avg_row * 20.0  # 0 .. 180

    # ---- left score ----
    min_col = min(c for _, c in p.cells)
    left = (COLS - 1 - min_col) * 1.0  # smaller col → bigger score

    # ---- neighbour bonus ----
    # Count adjacent occupied cells (8-neighbour)
    neighbour = 0
    for (r, c) in p.cells:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr, nc] == 1:
                    neighbour += 1
    neighbour_score = neighbour * 15.0

    # ---- wall bonus ----
    wall = 0.0
    max_col = max(c for _, c in p.cells)
    if min_col == 0:
        wall += 20.0   # touches left wall
    if max_col == COLS - 1:
        wall += 20.0   # touches right wall

    # ---- floor bonus ----
    # Extra bonus if piece sits directly on the bottom row
    if any(r == ROWS - 1 for r, _ in p.cells):
        wall += 50.0

    return bottom + left + neighbour_score + wall
