"""
Tests for validators.mesh_validator.MeshValidator.
"""

import numpy as np
import pytest

from core.mesh import Mesh
from core.element_block import ElementBlock
from validators.mesh_validator import MeshValidator
from validators.exceptions import MeshValidationError


def _valid_mesh() -> Mesh:
    coordinates = np.array([
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],
    ])
    block = ElementBlock(
        element_type="triangle",
        connectivity=np.array([[0, 1, 2], [1, 3, 2]]),
        material_ids=np.array([1, 1]),
    )
    return Mesh(coordinates=coordinates, elements=[block])


def test_valid_mesh_passes():
    report = MeshValidator.validate(_valid_mesh())
    assert report.is_valid
    assert report.errors == []


def test_validate_or_raise_returns_mesh_on_success():
    mesh = _valid_mesh()
    result = MeshValidator.validate_or_raise(mesh)
    assert result is mesh


def test_empty_elements_list_is_error():
    mesh = _valid_mesh()
    mesh.elements = []
    report = MeshValidator.validate(mesh)
    assert not report.is_valid
    assert any("no element blocks" in e for e in report.errors)


def test_out_of_range_node_index_is_error():
    mesh = _valid_mesh()
    mesh.elements[0].connectivity = np.array([[0, 1, 99]])  # 99 is out of range
    report = MeshValidator.validate(mesh)
    assert not report.is_valid
    assert any("outside valid range" in e for e in report.errors)


def test_negative_node_index_is_error():
    mesh = _valid_mesh()
    mesh.elements[0].connectivity = np.array([[0, 1, -1]])
    report = MeshValidator.validate(mesh)
    assert not report.is_valid
    assert any("outside valid range" in e for e in report.errors)


def test_wrong_node_count_for_element_type_is_error():
    mesh = _valid_mesh()
    # "triangle" must have 3 nodes; give it 4.
    mesh.elements[0].connectivity = np.array([[0, 1, 2, 3]])
    report = MeshValidator.validate(mesh)
    assert not report.is_valid
    assert any("expected 3 nodes" in e for e in report.errors)


def test_degenerate_element_is_error():
    mesh = _valid_mesh()
    # Node 1 repeated within a single triangle -> degenerate.
    mesh.elements[0].connectivity = np.array([[0, 1, 1]])
    report = MeshValidator.validate(mesh)
    assert not report.is_valid
    assert any("degenerate element" in e for e in report.errors)


def test_material_id_length_mismatch_is_error():
    mesh = _valid_mesh()
    mesh.elements[0].material_ids = np.array([1])  # only 1, but 2 elements
    report = MeshValidator.validate(mesh)
    assert not report.is_valid
    assert any("material_ids length" in e for e in report.errors)


def test_nan_coordinates_are_error():
    mesh = _valid_mesh()
    mesh.coordinates[0, 0] = np.nan
    report = MeshValidator.validate(mesh)
    assert not report.is_valid
    assert any("non-finite" in e for e in report.errors)


def test_unrecognized_element_type_is_warning_not_error():
    mesh = _valid_mesh()
    mesh.elements[0].element_type = "some_future_element_type"
    report = MeshValidator.validate(mesh)
    # Node count can't be sanity-checked -> warning, but not necessarily
    # invalid on its own.
    assert any("unrecognized element type" in w for w in report.warnings)


def test_multiple_issues_are_all_collected():
    """Collect-all-errors behavior: several independent problems should
    all show up in one report, not just the first one found."""
    mesh = _valid_mesh()
    # 2 elements, first one degenerate (repeated node 1).
    mesh.elements[0].connectivity = np.array([[0, 1, 1], [0, 1, 2]])
    mesh.elements[0].material_ids = np.array([1])  # length 1, but 2 elements now

    report = MeshValidator.validate(mesh)
    assert len(report.errors) >= 2


def test_validate_or_raise_raises_meshvalidationerror():
    mesh = _valid_mesh()
    mesh.elements[0].connectivity = np.array([[0, 1, 99]])

    with pytest.raises(MeshValidationError) as exc_info:
        MeshValidator.validate_or_raise(mesh)

    assert len(exc_info.value.errors) >= 1
