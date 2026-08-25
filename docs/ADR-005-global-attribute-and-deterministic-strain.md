# ADR-005: Global Attribute, Deterministic Strain, and Closed-Form Postprocessing

**Status:** Accepted
**Date:** 2026-07-13
**Deciders:** Project owner

## Context

The surrogate model needs to predict displacement, internal reaction
force, stress, von Mises stress, and safety factor. Two questions came
up while designing this: (1) how does whole-body loading information
(which isn't a property of any single node) get into the graph, and
(2) which of these five quantities actually need to be *learned* vs.
computed exactly from ones that are.

## Decisions

**1. Global attribute.** In addition to per-node and per-edge features,
the graph carries a single graph-level attribute vector (summarizing
e.g. total applied load, pinned-node count), following the Graph
Network formalism (Battaglia et al., 2018). It is encoded by its own
`GlobalEncoder`, updated each message-passing round alongside node and
edge state, and broadcast into every node's update.

**2. Strain is deterministic, not learned.** Strain is the symmetric
part of the displacement gradient (`epsilon = 1/2 (grad(u) + grad(u)^T)`),
fully determined by displacement alone. It is computed per element type
via the shape-function-derivative (B-matrix) formula for that type --
no force input, no learned parameters. This reuses the same
per-element-type dispatch pattern as ADR-004.

**3. Stress is learned; von Mises and safety factor are not.** Stress
is predicted by an MLP from strain (+ material properties), since the
constitutive relationship may not be assumed exactly linear-elastic in
all cases. Von Mises stress and safety factor are exact algebraic
functions of the stress tensor and material yield strength --
`von_mises(stress_tensor)` and `yield_strength / von_mises` -- and are
computed as plain functions, not additional MLP heads. Learning an
approximation to an exact formula would only add error to a
safety-critical derived quantity.

**4. Internal reaction force is a learned output, used as an
equilibrium consistency check, not a strain input.** Predicted internal
force is supervised directly (if ground truth is available) and/or
checked against the applied external force via an auxiliary
equilibrium loss (`|predicted_internal_force - applied_external_force|`
per node / summed globally). It is not an input to the strain
calculation -- strain does not require force at all (see #2).

**5. Training uses detached stage boundaries (Option B).** The
displacement/force-predicting weights are optimized only against
displacement/force loss (plus the equilibrium regularizer). Strain,
computed from that displacement, is treated as a fixed (detached)
input to the stress MLP, so the stress loss does not backpropagate
into the displacement-predicting weights. This keeps the primary
kinematic prediction (displacement) from being distorted by the
downstream stress objective.

## Consequences

- `graph_builder/element_formulas.py` holds the per-element-type
  B-matrix registry.
- `graph_builder/strain.py` computes strain with no learned parameters.
- `models/postprocess.py` holds `von_mises_stress()` and
  `safety_factor()` as plain functions, not `nn.Module`s.
- `models/decoders.py`'s `StressDecoder` takes strain as a detached
  tensor.
- Loss composition: `loss = w1*L_displacement + w2*L_force_supervised
  + w3*L_equilibrium + w4*L_stress`, with weights tuned rather than an
  unweighted sum (terms live at different numeric scales).

## Open Questions (deferred until Graph Builder implementation)
1. B-matrix evaluation point for quads: centroid only, or Gauss-point
   integration with node-level extrapolation?
2. Exact contents of the global attribute vector beyond total applied
   load (pinned-node count? hole count/geometry, given the reference
   dataset varies these?).
3. Whether material properties (Young's modulus, yield strength) are
   constant across the dataset or a per-sample input to the model.

## Related ADRs

- **ADR-006 (superseded):** Originally documented the SFEM incoherence
  that blocked physics-cascade training. Now superseded: SFEM is dropped
  entirely, replaced by FEniCSx synthetic data with guaranteed coherent
  `(u, sigma)` pairs. The physics cascade described here (decisions #2,
  #3, #5) is **fully unblocked and trainable**.
- **ADR-007:** Captures the 6 formal constraints on the FEniCSx dataset
  generation pipeline (HDF5 schema, P95 scaling, SF >= 1.0, CG2
  compatibility, linear scaling gate, graph diameter monitoring).
