"""
Custom exceptions for mesh loading module.
"""


class UnsupportedMeshFormatError(Exception):
    """Raised when no parser exists for the given mesh file format."""
    pass
