import meshio
from .base_parser import BaseParser


class MSHParser(BaseParser):
    """
    Parser for Gmsh `.msh` mesh files.
    """

    def parse(self, file_path: str) -> meshio.Mesh:
        return meshio.read(file_path)
