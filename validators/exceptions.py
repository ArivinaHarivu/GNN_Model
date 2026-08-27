"""
Custom exceptions for the mesh validation module.
"""

from typing import List


class MeshValidationError(Exception):
    """
    Raised when a Mesh fails validation.

    Carries the full list of issues found (see MeshValidator), rather
    than just the first one, so a caller can surface everything wrong
    with a mesh in one pass.
    """

    def __init__(self, errors: List[str]):
        self.errors = errors
        message = (
            f"Mesh failed validation with {len(errors)} error(s):\n"
            + "\n".join(f"  - {error}" for error in errors)
        )
        super().__init__(message)
