"""Optional Abaqus data for the single-hole plate in Section 5.2.

Set INCRE_DEM_ABAQUS to a directory containing the reference files or the
original plate directory with abaqus_reference/onehole and PINNs subfolders.
Neither solver uses the Abaqus solution in its objective.
"""

import os
from pathlib import Path

import numpy as np


PLATE_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = Path(
    os.environ.get("INCRE_DEM_ABAQUS", PLATE_DIR / "abaqus_reference" / "onehole")
).expanduser()
PROFILE_DIR = REFERENCE_DIR
if (REFERENCE_DIR / "abaqus_reference" / "onehole").is_dir():
    PROFILE_DIR = REFERENCE_DIR / "PINNs"
    REFERENCE_DIR = REFERENCE_DIR / "abaqus_reference" / "onehole"


def load_fields(n_points):
    """Read displacement magnitude and von Mises stress in training-point order."""
    paths = [REFERENCE_DIR / name for name in ("U_mag.npy", "MISES.npy")]
    if not any(path.is_file() for path in paths):
        print("No Abaqus fields supplied. Skipping relative errors and error contours.")
        return None

    values = []
    for path in paths:
        table = np.load(path, allow_pickle=False)
        if table.ndim != 2 or table.shape[0] != n_points or table.shape[1] < 2:
            raise ValueError(f"{path} must contain {n_points} rows and at least two columns.")
        values.append(np.ascontiguousarray(table[:, 1]))
    return tuple(values)


def load_profiles():
    """Read the first sheet of each optional section workbook, without headers."""
    x_path = PROFILE_DIR / "hole_abaqus_x=0.xlsx"
    y_path = PROFILE_DIR / "hole_abaqus_y=0.xlsx"
    if not x_path.is_file() and not y_path.is_file():
        return None

    from openpyxl import load_workbook

    def columns(path, count):
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = workbook.worksheets[0].iter_rows(max_col=count, values_only=True)
            return np.asarray(list(rows), dtype=float).T
        finally:
            workbook.close()

    return columns(x_path, 3), columns(y_path, 2)
