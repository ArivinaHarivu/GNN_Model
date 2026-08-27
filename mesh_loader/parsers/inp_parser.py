import meshio
from .base_parser import BaseParser


class INPParser(BaseParser):
    """
    Parser for Abaqus `.inp` mesh files.
    """

    def parse(self, file_path: str) -> meshio.Mesh:
        return meshio.read(file_path)
