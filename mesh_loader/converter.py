"""
converter.py

Converts external mesh representations (meshio.Mesh) into the project's
canonical Mesh object.

This is the single translation layer between meshio and the project's
engineering domain model (see ADR: "Converter Introduction", and
ADR-004 for why elements are grouped into typed blocks).
"""

from typing import List, Optional

import meshio
import numpy as np

from core.mesh import Mesh
from core.element_block import ElementBlock

# --------------------------------------------------------------------------
# Cell types that represent actual analysis elements (volumetric or shell).
# Everything else -- point/line entities used for boundary condition
# tagging, node sets, etc. -- is excluded from the elements list below.
#
# Kept explicit rather than inferred, so adding support for a new element
# type is a conscious decision rather than an accident.
# --------------------------------------------------------------------------
_ANALYSIS_CELL_TYPES = {
    "triangle", "triangle6",
    "quad", "quad8", "quad9",
    "tetra", "tetra10",
    "hexahedron", "hexahedron20", "hexahedron27",
    "wedge", "wedge15",
    "pyramid", "pyramid13",
}


def _materials_from_cell_sets(mesh: meshio.Mesh,
                               block_index: int,
                               num_elements: int) -> Optional[np.ndarray]:
    """
    Derive per-element material IDs from meshio's `cell_sets` structure.

    Abaqus `.inp` files (and some Gmsh exports) assign materials/sections
    via named element sets rather than the `gmsh:physical` cell-data tag
    that `meshio_to_mesh` checks first. `mesh.cell_sets` maps each set
    name to a list of per-block index arrays (one entry per cell block,
    aligned with `mesh.cells`); wherever an element index appears in a
    set, we assign it a numeric material ID.

    Set names are ordinal-encoded in sorted order for a stable mapping
    across runs. Elements not covered by any set are left as -1.

    Parameters
    ----------
    mesh : meshio.Mesh
        The source mesh.
    block_index : int
        Index of the cell block being processed, into `mesh.cells`.
    num_elements : int
        Number of elements in this block (for sizing the output array).

    Returns
    -------
    Optional[np.ndarray]
        Shape (num_elements,) material IDs, or None if `mesh.cell_sets`
        is empty or covers none of this block's elements.
    """
    if not mesh.cell_sets:
        return None

    material_ids = np.full(num_elements, -1, dtype=np.int64)

    for material_id, set_name in enumerate(sorted(mesh.cell_sets.keys())):
        indices_per_block = mesh.cell_sets[set_name]
        if block_index >= len(indices_per_block):
            continue
        block_indices = indices_per_block[block_index]
        if block_indices is None or len(block_indices) == 0:
            continue
        material_ids[np.asarray(block_indices, dtype=np.int64)] = material_id

    if np.all(material_ids == -1):
        return None
    return material_ids


def meshio_to_mesh(mesh: meshio.Mesh) -> Mesh:
    """
    Convert a meshio.Mesh into the project's canonical Mesh.

    Parameters
    ----------
    mesh : meshio.Mesh
        Mesh read using meshio.

    Returns
    -------
    Mesh
        Canonical engineering mesh representation, with elements grouped
        into typed `ElementBlock`s (see ADR-004). Mixed element types
        (e.g. triangles and quads in the same mesh) are supported --
        each type becomes its own block rather than being merged or
        rejected.

    Raises
    ------
    ValueError
        If no recognized analysis element blocks are found, or if a
        block's material tags don't match its element count.

    Notes
    -----
    Only cell blocks whose type is a recognized analysis element type
    (see `_ANALYSIS_CELL_TYPES`) are included. Auxiliary blocks such as
    `vertex` or `line` -- commonly emitted by Gmsh/Abaqus for tagging or
    node sets -- are intentionally excluded, and recorded under
    `excluded_cell_types` in the returned Mesh's metadata.

    Material IDs are read from `cell_data["gmsh:physical"]` if present
    (typical for Gmsh exports), otherwise from `cell_sets` (typical for
    Abaqus `.inp` files, where materials are assigned via named element
    sets). If neither is present, `material_ids` is None for that block.
    """
    # --------------------------------------------------------------
    # Coordinates
    #
    # Explicitly copied. Per the "Memory Ownership" decision: the
    # Converter must own its data rather than hold a reference into a
    # meshio-owned buffer. Correctness over eliminating one copy.
    # --------------------------------------------------------------
    coordinates = np.array(mesh.points, copy=True)

    # --------------------------------------------------------------
    # Elements
    #
    # One ElementBlock per recognized analysis cell block. No merging
    # across types, so no risk of trying to stack incompatible
    # connectivity shapes.
    # --------------------------------------------------------------
    physical_tags = mesh.cell_data.get("gmsh:physical")
    if physical_tags is not None and len(physical_tags) != len(mesh.cells):
        raise ValueError(
            f"cell_data['gmsh:physical'] length ({len(physical_tags)}) "
            f"does not match the number of cell blocks ({len(mesh.cells)}); "
            "cannot reliably align material tags to elements."
        )

    element_blocks: List[ElementBlock] = []
    material_sources: List[Optional[str]] = []
    excluded_types = set()

    for block_index, block in enumerate(mesh.cells):
        if block.type not in _ANALYSIS_CELL_TYPES:
            excluded_types.add(block.type)
            continue

        connectivity = np.array(block.data, dtype=np.int64, copy=True)

        material_ids: Optional[np.ndarray] = None
        material_source: Optional[str] = None

        if physical_tags is not None:
            material_ids = np.array(physical_tags[block_index], copy=True)
            if material_ids.shape[0] != connectivity.shape[0]:
                raise ValueError(
                    f"Material tag count ({material_ids.shape[0]}) for "
                    f"cell block {block_index} (type '{block.type}') does "
                    f"not match its element count ({connectivity.shape[0]})."
                )
            material_source = "gmsh:physical"
        else:
            material_ids = _materials_from_cell_sets(
                mesh, block_index, connectivity.shape[0]
            )
            if material_ids is not None:
                material_source = "cell_sets"

        element_blocks.append(ElementBlock(
            element_type=block.type,
            connectivity=connectivity,
            material_ids=material_ids,
        ))
        material_sources.append(material_source)

    if not element_blocks:
        raise ValueError(
            "No recognized analysis element blocks found in mesh. "
            f"Cell types present: {[c.type for c in mesh.cells]}"
        )

    # --------------------------------------------------------------
    # Boundary conditions & loads from point_data
    #
    # Some parsers (e.g. H5Parser) pack per-node boundary conditions
    # and load vectors into meshio.point_data.  Extract them here so
    # the converter stays format-agnostic.
    # --------------------------------------------------------------
    boundary_conditions: Optional[np.ndarray] = None
    if "boundary_conditions" in mesh.point_data:
        boundary_conditions = np.array(
            mesh.point_data["boundary_conditions"], copy=True
        )

    loads: Optional[np.ndarray] = None
    if "loads" in mesh.point_data:
        loads = np.array(mesh.point_data["loads"], copy=True)

    # --------------------------------------------------------------
    # Targets from point_data
    #
    # FEA solution fields that parsers store in point_data are
    # collected into metadata["targets"] for GraphBuilder to attach
    # as y_<key> tensors.
    # --------------------------------------------------------------
    _TARGET_KEYS = [
        "displacement", "reaction_force",
        "stress", "strain",
        "von_mises", "safety_factor",
    ]
    targets = {}
    for key in _TARGET_KEYS:
        if key in mesh.point_data:
            targets[key] = np.array(mesh.point_data[key], copy=True)

    # --------------------------------------------------------------
    # Metadata
    # --------------------------------------------------------------
    metadata = {
        "source": "meshio",
        "num_nodes": coordinates.shape[0],
        "num_element_blocks": len(element_blocks),
        "element_types": [block.element_type for block in element_blocks],
        "material_sources": material_sources,
        "excluded_cell_types": sorted(excluded_types),
        "point_data_keys": list(mesh.point_data.keys()),
        "cell_data_keys": list(mesh.cell_data.keys()),
    }

    if targets:
        metadata["targets"] = targets

    # Total load magnitude (e.g. from H5Parser's Load_Class mapping)
    if hasattr(mesh, "field_data") and "total_load_magnitude" in mesh.field_data:
        magnitude_arr = mesh.field_data["total_load_magnitude"]
        metadata["total_load_magnitude"] = float(magnitude_arr[0])

    return Mesh(
        coordinates=coordinates,
        elements=element_blocks,
        loads=loads,
        boundary_conditions=boundary_conditions,
        mesh_metadata=metadata,
    )
