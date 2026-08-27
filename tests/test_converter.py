"""
Tests for mesh_loader.converter.meshio_to_mesh.
"""

import numpy as np
import pytest

from mesh_loader.converter import meshio_to_mesh


def test_single_type_mesh_produces_one_block(single_type_meshio_mesh):
    mesh = meshio_to_mesh(single_type_meshio_mesh)

    assert len(mesh.elements) == 1
    assert mesh.elements[0].element_type == "triangle"
    assert mesh.elements[0].connectivity.shape == (2, 3)
    assert mesh.num_elements == 2


def test_mixed_type_mesh_produces_separate_blocks(mixed_type_meshio_mesh):
    """Regression test: mixed element types used to raise or silently
    corrupt data via np.vstack. Per ADR-004, they must now succeed as
    separate typed blocks."""
    mesh = meshio_to_mesh(mixed_type_meshio_mesh)

    assert mesh.element_types == ["triangle", "quad"]
    assert mesh.elements[0].connectivity.shape == (1, 3)
    assert mesh.elements[1].connectivity.shape == (1, 4)
    assert mesh.num_elements == 2


def test_vertex_blocks_are_excluded(meshio_mesh_with_vertex_tags):
    mesh = meshio_to_mesh(meshio_mesh_with_vertex_tags)

    assert len(mesh.elements) == 1
    assert mesh.mesh_metadata["excluded_cell_types"] == ["vertex"]


def test_gmsh_physical_materials_attached(meshio_mesh_with_gmsh_physical):
    mesh = meshio_to_mesh(meshio_mesh_with_gmsh_physical)

    assert np.array_equal(mesh.elements[0].material_ids, np.array([7, 7]))
    assert mesh.mesh_metadata["material_sources"] == ["gmsh:physical"]


def test_cell_sets_materials_attached(meshio_mesh_with_cell_sets):
    """Regression test: Abaqus-style cell_sets materials were previously
    silently dropped (only gmsh:physical was checked)."""
    mesh = meshio_to_mesh(meshio_mesh_with_cell_sets)

    material_ids = mesh.elements[0].material_ids
    assert material_ids is not None
    # ALUMINUM sorts before STEEL alphabetically -> ALUMINUM=0, STEEL=1
    assert material_ids[0] == 1  # element 0 -> STEEL
    assert material_ids[1] == 0  # element 1 -> ALUMINUM
    assert mesh.mesh_metadata["material_sources"] == ["cell_sets"]


def test_no_material_source_gives_none(single_type_meshio_mesh):
    mesh = meshio_to_mesh(single_type_meshio_mesh)

    assert mesh.elements[0].material_ids is None
    assert mesh.mesh_metadata["material_sources"] == [None]


def test_mesh_with_no_analysis_elements_raises(triangle_points):
    import meshio
    only_vertex = meshio.Mesh(triangle_points, [("vertex", np.array([[0]]))])

    with pytest.raises(ValueError, match="No recognized analysis element blocks"):
        meshio_to_mesh(only_vertex)


def test_coordinates_are_copied_not_referenced(single_type_meshio_mesh):
    mesh = meshio_to_mesh(single_type_meshio_mesh)
    original_points = single_type_meshio_mesh.points.copy()

    mesh.coordinates[0, 0] = 999.0

    assert np.array_equal(single_type_meshio_mesh.points, original_points), (
        "Mesh.coordinates must not alias meshio's internal buffer "
        "(Memory Ownership decision)."
    )
