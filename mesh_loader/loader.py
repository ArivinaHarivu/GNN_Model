"""
Public API for loading engineering meshes.
"""

from core.mesh import Mesh

from mesh_loader.parser_factory import ParserFactory
from mesh_loader.converter import meshio_to_mesh
from validators.mesh_validator import MeshValidator


def load_mesh(file_path: str, validate: bool = True) -> Mesh:
    """
    Load an engineering mesh into the project's canonical Mesh object.

    Follows the pipeline in ARCHITECTURE.md: Mesh File -> Parser ->
    Mesh -> Validation. Preprocessing and Graph Building happen
    downstream of this function, not inside it.

    Parameters
    ----------
    file_path : str
        Path to the mesh file to load.
    validate : bool, default True
        If True (default), the loaded Mesh is validated before being
        returned, and MeshValidationError is raised if validation
        fails. Set to False to skip validation (e.g. for debugging a
        malformed file interactively).

    Returns
    -------
    Mesh
        Canonical engineering mesh representation.

    Raises
    ------
    validators.exceptions.MeshValidationError
        If `validate=True` and the loaded mesh fails validation.
    """
    parser = ParserFactory.get_parser(file_path)

    raw_mesh = parser.parse(file_path)

    mesh = meshio_to_mesh(raw_mesh)

    if validate:
        mesh = MeshValidator.validate_or_raise(mesh)

    return mesh
