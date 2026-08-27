"""
h5_parser.py

Parser for FEniCSx/SFEM HDF5 (.h5) mesh files from the cmudrc/SFEM dataset.

These files store mesh geometry, boundary conditions, and FEA solution
fields (displacement, stress, von Mises) in a flat HDF5 layout.  This
parser reads them into a ``meshio.Mesh`` so the downstream Converter
can translate to the project's canonical ``Mesh`` without any
format-specific logic.

Expected HDF5 keys
-------------------
Vertices      (N, 3)      float64   Node coordinates
Facets        (E, 10)     int32     Tet10 connectivity, 10-node (0-based)
Fixed_Facet   (N, 2)      int64     Per-node boundary-condition flags
Load_Class    (1,)        bytes     "small_Load" | "medium_Load" | "large_Load"
u             (N, 3)      float64   Displacement (target)
StressTensor  (N, 3, 3)   float64   Full stress tensor (target)
VonMises      (N, 1)      float64   Von Mises stress (target)
Cell_Faces    (F, 3)      int32     Surface triangulation (not used)
"""

import numpy as np
import h5py
import meshio

from .base_parser import BaseParser


# Mapping from Load_Class string → total applied load magnitude (Newtons).
# Source: SFEM dataset documentation (CMU Design Research Collective).
_LOAD_CLASS_MAGNITUDES = {
    "small_Load": 200.0,
    "medium_Load": 2000.0,
    "large_Load": 20000.0,
}


def _stress_tensor_to_voigt(tensor: np.ndarray) -> np.ndarray:
    """
    Convert a full symmetric stress tensor to Voigt notation.

    Parameters
    ----------
    tensor : np.ndarray
        Shape ``(N, 3, 3)`` — full 3×3 stress tensor per node.

    Returns
    -------
    np.ndarray
        Shape ``(N, 6)`` — Voigt components
        ``[σxx, σyy, σzz, σxy, σyz, σxz]``.
    """
    return np.column_stack([
        tensor[:, 0, 0],  # σxx
        tensor[:, 1, 1],  # σyy
        tensor[:, 2, 2],  # σzz
        tensor[:, 0, 1],  # σxy
        tensor[:, 1, 2],  # σyz
        tensor[:, 0, 2],  # σxz
    ])


class H5Parser(BaseParser):
    """
    Parser for SFEM/FEniCSx HDF5 mesh files.

    Reads the flat HDF5 layout into a ``meshio.Mesh``, packing
    boundary conditions and FEA solution fields into ``point_data``
    so the Converter can pick them up generically.

    The ``Load_Class`` string is resolved to a numeric magnitude and
    stored in ``field_data["total_load_magnitude"]``.
    """

    def parse(self, file_path: str) -> meshio.Mesh:
        """
        Parse an SFEM .h5 file and return its meshio representation.

        Parameters
        ----------
        file_path : str
            Path to the .h5 file.

        Returns
        -------
        meshio.Mesh
            meshio-compatible object with geometry in ``points``/``cells``
            and physics data in ``point_data``/``field_data``.
        """
        with h5py.File(file_path, "r") as f:
            points = np.array(f["Vertices"], dtype=np.float64)
            connectivity = np.array(f["Facets"], dtype=np.int64)

            point_data = {}

            # --- Boundary conditions ---
            # Column 0 = is_fixed (Dirichlet constraint, displacement = 0)
            # Column 1 = is_on_surface (geometric, not a constraint)
            # Only column 0 is a mechanical boundary condition.
            if "Fixed_Facet" in f:
                fixed_facet = np.array(f["Fixed_Facet"], dtype=np.int64)
                point_data["boundary_conditions"] = fixed_facet[:, 0:1]

            # --- Targets ---
            if "u" in f:
                point_data["displacement"] = np.array(
                    f["u"], dtype=np.float64
                )

            if "StressTensor" in f:
                raw_stress = np.array(f["StressTensor"], dtype=np.float64)
                point_data["stress"] = _stress_tensor_to_voigt(raw_stress)

            if "VonMises" in f:
                point_data["von_mises"] = np.array(
                    f["VonMises"], dtype=np.float64
                ).squeeze()  # (N, 1) → (N,)

            # --- Load class → magnitude ---
            field_data = {}
            if "Load_Class" in f:
                raw = f["Load_Class"][0]
                # h5py returns bytes; decode to str
                load_class = (
                    raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                )
                magnitude = _LOAD_CLASS_MAGNITUDES.get(load_class)
                if magnitude is None:
                    raise ValueError(
                        f"Unknown Load_Class '{load_class}'. "
                        f"Expected one of {list(_LOAD_CLASS_MAGNITUDES.keys())}."
                    )
                field_data["total_load_magnitude"] = np.array(
                    [magnitude], dtype=np.float64
                )
                field_data["load_class"] = load_class

        cells = [meshio.CellBlock("tetra10", connectivity)]

        return meshio.Mesh(
            points=points,
            cells=cells,
            point_data=point_data,
            field_data=field_data,
        )
