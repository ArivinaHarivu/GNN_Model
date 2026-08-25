"""
Tests for mesh_loader.parser_factory.
"""

import pytest

from mesh_loader.parser_factory import ParserFactory
from mesh_loader.exceptions import UnsupportedMeshFormatError
from mesh_loader.parsers.vtk_parser import VTKParser
from mesh_loader.parsers.msh_parser import MSHParser
from mesh_loader.parsers.inp_parser import INPParser


@pytest.mark.parametrize("extension,expected_class", [
    (".vtk", VTKParser),
    (".vtu", VTKParser),
    (".msh", MSHParser),
    (".inp", INPParser),
])
def test_resolves_registered_extensions(extension, expected_class):
    parser = ParserFactory.get_parser(f"mesh{extension}")
    assert isinstance(parser, expected_class)


def test_extension_matching_is_case_insensitive():
    parser = ParserFactory.get_parser("mesh.VTK")
    assert isinstance(parser, VTKParser)


def test_unsupported_extension_raises():
    with pytest.raises(UnsupportedMeshFormatError):
        ParserFactory.get_parser("mesh.stl")


def test_no_extension_raises():
    with pytest.raises(UnsupportedMeshFormatError):
        ParserFactory.get_parser("mesh_with_no_extension")
