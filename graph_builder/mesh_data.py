"""
mesh_data.py

Custom PyTorch Geometric Data subclass that correctly handles batching
of mesh-specific tensors.

The standard ``torch_geometric.data.Data`` class auto-increments tensors
registered in ``__inc__`` when graphs are batched by ``DataLoader``. By
default it only knows about ``edge_index``. Our ``elem_conn`` tensor
(element-to-node connectivity) also contains node indices and must be
incremented by ``num_nodes`` when batching — otherwise all element
connectivities point into the first graph's nodes.

This class is a drop-in replacement for ``Data`` throughout the pipeline.
All existing code that reads ``data.x``, ``data.edge_index``, etc. is
unaffected.
"""

from torch_geometric.data import Data


class MeshData(Data):
    """
    PyG Data subclass that teaches the DataLoader how to batch
    mesh-specific index tensors.

    Extra attributes
    ----------------
    elem_conn : torch.Tensor, shape ``(E_elem, nodes_per_elem)``
        Element-to-node connectivity. Node indices are local to each
        graph; the DataLoader increments them by ``num_nodes`` when
        batching, matching the same shift applied to ``edge_index``.
    elem_batch : torch.Tensor, shape ``(E_elem,)``, optional
        Graph index for each element (analogous to PyG's ``batch``
        for nodes). Added automatically by ``Batch.from_data_list``.
    """

    def __inc__(self, key: str, value, *args, **kwargs) -> int:  # type: ignore[override]
        """
        Return the increment to apply when batching a tensor with the
        given key.

        ``elem_conn`` contains node indices → increment by ``num_nodes``.
        Everything else delegates to the parent class.
        """
        if key == "elem_conn":
            return self.num_nodes  # type: ignore[return-value]
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key: str, value, *args, **kwargs) -> int:  # type: ignore[override]
        """
        Return the dimension along which tensors are concatenated when batching.

        ``elem_conn`` is concatenated along dim 0 (one row per element),
        matching the default behaviour for edge_index-like tensors.
        """
        if key == "elem_conn":
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)
