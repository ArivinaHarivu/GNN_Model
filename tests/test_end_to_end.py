"""
End-to-end tests for mesh_loader.loader.load_mesh: real file on disk,
through ParserFactory -> Parser -> Converter -> Validator.
"""

import numpy as np
import meshio
import pytest

from mesh_loader.loader import load_mesh
from validators.exceptions import MeshValidationError


@pytest.fixture
def vtk_file_path(tmp_path, single_type_meshio_mesh):
    path = tmp_path / "mesh.vtk"
    single_type_meshio_mesh.write(str(path))
    return str(path)


@pytest.fixture
def vtu_file_path(tmp_path, single_type_meshio_mesh):
    path = tmp_path / "mesh.vtu"
    single_type_meshio_mesh.write(str(path))
    return str(path)


def test_load_mesh_end_to_end_vtk(vtk_file_path):
    mesh = load_mesh(vtk_file_path)

    assert mesh.num_elements == 2
    assert mesh.element_types == ["triangle"]
    assert mesh.coordinates.shape[0] == 6


def test_load_mesh_end_to_end_vtu(vtu_file_path):
    mesh = load_mesh(vtu_file_path)

    assert mesh.num_elements == 2
    assert mesh.coordinates.shape[0] == 6


def test_load_mesh_validates_by_default(vtk_file_path):
    """load_mesh should validate automatically per ARCHITECTURE.md's
    Mesh -> Validation pipeline step -- a well-formed file should pass
    straight through without the caller doing anything extra."""
    mesh = load_mesh(vtk_file_path)  # would raise MeshValidationError if invalid
    assert mesh is not None


def test_load_mesh_can_skip_validation(vtk_file_path):
    mesh = load_mesh(vtk_file_path, validate=False)
    assert mesh is not None


def test_load_mesh_mixed_elements_end_to_end(tmp_path, mixed_type_meshio_mesh):
    path = tmp_path / "mixed.vtk"
    mixed_type_meshio_mesh.write(str(path))

    mesh = load_mesh(str(path))

    assert mesh.element_types == ["triangle", "quad"]
