"""
mesh_validator.py

Validates a canonical Mesh for structural soundness before it proceeds
to Preprocessing / Graph Building (see ARCHITECTURE.md's pipeline:
Mesh -> Validation -> Preprocessing -> Graph Builder).

Validation is per-ElementBlock (ADR-004), and collects every issue
found rather than raising on the first one -- a person debugging a bad
mesh file benefits from seeing everything wrong in one pass, the same
way a solver's input-checker would report all input errors at once.

This module is NumPy-only, no PyTorch, per "Engineering first, AI
second."
"""

from dataclasses import dataclass, field
from typing import List

import numpy as np

from core.mesh import Mesh
from validators.exceptions import MeshValidationError

# --------------------------------------------------------------------------
# Expected node count per recognized element type. Used to sanity-check
# that a block's connectivity wasn't corrupted or mislabeled. Kept
# explicit and separate from converter.py's _ANALYSIS_CELL_TYPES, since
# this module must also validate Mesh objects built directly (e.g. in
# tests, or a future data-augmentation pipeline), not only ones that
# passed through the Converter.
# --------------------------------------------------------------------------
_EXPECTED_NODE_COUNTS = {
    "triangle": 3, "triangle6": 6,
    "quad": 4, "quad8": 8, "quad9": 9,
    "tetra": 4, "tetra10": 10,
    "hexahedron": 8, "hexahedron20": 20, "hexahedron27": 27,
    "wedge": 6, "wedge15": 15,
    "pyramid": 5, "pyramid13": 13,
}


@dataclass
class ValidationReport:
    """
    Result of validating a Mesh.

    Parameters
    ----------
    errors : List[str]
        Problems that make the mesh unsafe to use downstream (e.g. an
        out-of-range node index). Non-empty errors means the mesh
        should not proceed to Preprocessing / Graph Building.
    warnings : List[str]
        Problems that are suspicious but not necessarily fatal (e.g. an
        unrecognized element type that couldn't be sanity-checked).
    """
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True if there are no errors (warnings are still allowed)."""
        return len(self.errors) == 0


class MeshValidator:
    """
    Validates canonical Mesh objects for structural soundness.

    Does NOT check element quality (aspect ratio, Jacobian positivity,
    etc.) -- that is FEA-solver-grade validation and out of scope here.
    This checks that the data structure itself is sound: indices in
    range, shapes consistent, no degenerate connectivity.
    """

    @classmethod
    def validate(cls, mesh: Mesh) -> ValidationReport:
        """
        Validate a Mesh, collecting all issues found.

        Parameters
        ----------
        mesh : Mesh
            The canonical mesh to validate.

        Returns
        -------
        ValidationReport
            All errors and warnings found. Check `.is_valid` or use
            `validate_or_raise` if you want an exception instead.
        """
        report = ValidationReport()

        cls._validate_coordinates(mesh, report)

        if not mesh.elements:
            report.errors.append("Mesh has no element blocks.")
        else:
            num_nodes = (
                mesh.coordinates.shape[0]
                if mesh.coordinates is not None and mesh.coordinates.ndim == 2
                else 0
            )
            for block_index, block in enumerate(mesh.elements):
                cls._validate_block(block_index, block, num_nodes, report)

        return report

    @classmethod
    def validate_or_raise(cls, mesh: Mesh) -> Mesh:
        """
        Validate a Mesh and raise MeshValidationError if any errors are
        found. Returns the mesh unchanged on success, so this can be
        chained inline: `mesh = MeshValidator.validate_or_raise(mesh)`.
        """
        report = cls.validate(mesh)
        if not report.is_valid:
            raise MeshValidationError(report.errors)
        return mesh

    # ----------------------------------------------------------------
    # Internal checks
    # ----------------------------------------------------------------

    @staticmethod
    def _validate_coordinates(mesh: Mesh, report: ValidationReport) -> None:
        if mesh.coordinates is None:
            report.errors.append("Mesh.coordinates is None.")
            return

        if mesh.coordinates.ndim != 2:
            report.errors.append(
                f"Mesh.coordinates must be 2D (num_nodes, ndim), got "
                f"shape {mesh.coordinates.shape}."
            )
            return

        num_nodes, ndim = mesh.coordinates.shape

        if num_nodes == 0:
            report.errors.append("Mesh.coordinates has zero nodes.")

        if ndim not in (2, 3):
            report.errors.append(
                f"Mesh.coordinates has {ndim} spatial dimensions; "
                "expected 2 or 3."
            )

        if not np.all(np.isfinite(mesh.coordinates)):
            num_bad = np.sum(~np.isfinite(mesh.coordinates))
            report.errors.append(
                f"Mesh.coordinates contains {num_bad} non-finite value(s) "
                "(NaN or Inf)."
            )

    @staticmethod
    def _validate_block(block_index: int,
                         block,
                         num_nodes: int,
                         report: ValidationReport) -> None:
        prefix = f"ElementBlock[{block_index}] (type='{block.element_type}')"

        if block.connectivity is None or block.connectivity.size == 0:
            report.errors.append(f"{prefix}: connectivity is empty.")
            return

        if block.connectivity.ndim != 2:
            report.errors.append(
                f"{prefix}: connectivity must be 2D "
                f"(num_elements, nodes_per_element), got shape "
                f"{block.connectivity.shape}."
            )
            return

        # -- Node count sanity check against known element types --
        expected_nodes = _EXPECTED_NODE_COUNTS.get(block.element_type)
        if expected_nodes is None:
            report.warnings.append(
                f"{prefix}: unrecognized element type, cannot sanity-check "
                "node count."
            )
        elif block.nodes_per_element != expected_nodes:
            report.errors.append(
                f"{prefix}: expected {expected_nodes} nodes per element, "
                f"got {block.nodes_per_element}."
            )

        # -- Index range check --
        if num_nodes > 0:
            min_index = int(block.connectivity.min())
            max_index = int(block.connectivity.max())
            if min_index < 0 or max_index >= num_nodes:
                report.errors.append(
                    f"{prefix}: connectivity references node indices "
                    f"outside valid range [0, {num_nodes}); found range "
                    f"[{min_index}, {max_index}]."
                )

        # -- Degenerate element check (repeated node index in one element) --
        num_unique_per_row = np.array([
            len(np.unique(row)) for row in block.connectivity
        ])
        degenerate_rows = np.where(
            num_unique_per_row != block.connectivity.shape[1]
        )[0]
        if degenerate_rows.size > 0:
            report.errors.append(
                f"{prefix}: {degenerate_rows.size} degenerate element(s) "
                f"with repeated node indices (element indices: "
                f"{degenerate_rows.tolist()[:10]}"
                f"{'...' if degenerate_rows.size > 10 else ''})."
            )

        # -- Material tag alignment (defense in depth; converter.py
        #    already guarantees this, but Mesh may be built directly) --
        if block.material_ids is not None:
            if block.material_ids.shape[0] != block.connectivity.shape[0]:
                report.errors.append(
                    f"{prefix}: material_ids length "
                    f"({block.material_ids.shape[0]}) does not match "
                    f"element count ({block.connectivity.shape[0]})."
                )
