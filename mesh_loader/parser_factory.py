"""
parser_factory.py

Factory responsible for selecting the appropriate parser based on the
mesh file format.
"""

import os

from mesh_loader.parsers.vtk_parser import VTKParser
from mesh_loader.parsers.inp_parser import INPParser
from mesh_loader.parsers.msh_parser import MSHParser
from mesh_loader.parsers.h5_parser import H5Parser
from mesh_loader.exceptions import UnsupportedMeshFormatError


class ParserFactory:
    """
    Factory responsible for returning the appropriate parser
    for a given mesh file.
    """

    _PARSER_REGISTRY = {
        ".vtk": VTKParser,
        ".vtu": VTKParser,
        ".inp": INPParser,
        ".msh": MSHParser,
        ".h5": H5Parser,
    }
    # TODO: implement a method to support dynamic parser registration.

    @classmethod
    def get_parser(cls, file_path: str):
        """
        Return the appropriate parser based on the file extension.

        Parameters
        ----------
        file_path : str
            Path to the mesh file.

        Returns
        -------
        BaseParser
            Instance of the appropriate parser.

        Raises
        ------
        UnsupportedMeshFormatError
            If no parser is registered for the given extension.
        """
        _, extension = os.path.splitext(file_path)
        extension = extension.lower()

        parser_class = cls._PARSER_REGISTRY.get(extension)

        if parser_class is None:
            raise UnsupportedMeshFormatError(
                f"Unsupported mesh format: '{extension}'"
            )
        return parser_class()
