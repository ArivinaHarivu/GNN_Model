from graph_builder.graph_builder import GraphBuilder

# MeshData requires PyG; import conditionally to keep the package
# usable for pure-NumPy operations (edge extraction, feature extraction).
try:
    from graph_builder.mesh_data import MeshData
except ImportError:
    pass

__all__ = ["GraphBuilder", "MeshData"]
