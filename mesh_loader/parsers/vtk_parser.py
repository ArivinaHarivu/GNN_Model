import meshio
from .base_parser import BaseParser


class VTKParser(BaseParser):
    """
    Parser for VTK/VTU mesh files.
    """

    def parse(self, file_path: str) -> meshio.Mesh:
        return meshio.read(file_path)
