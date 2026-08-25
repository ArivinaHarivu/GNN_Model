"""
base_parser.py

Defines a common interface that every mesh parser must follow and
implement.
"""

from abc import ABC, abstractmethod
import meshio


class BaseParser(ABC):
    """
    Abstract base class for all mesh parsers.

    Every parser reads an external mesh file and returns the `meshio.Mesh`
    library representation. Parsers are intentionally thin: they do not
    construct the project's canonical `Mesh` object -- that translation is
    the Converter's responsibility (see ADR: "Parser Responsibilities" /
    "Converter Introduction").
    """

    @abstractmethod
    def parse(self, file_path: str) -> meshio.Mesh:
        """
        Parse the external mesh file and return its meshio representation.

        Parameters
        ----------
        file_path : str
            Path to the mesh file.

        Returns
        -------
        meshio.Mesh
            The library-native mesh representation, to be converted into
            the project's canonical Mesh by the Converter.
        """
        raise NotImplementedError
