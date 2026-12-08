"""Validation rules for NeuroRoute execution plans."""

from __future__ import annotations

from neuroroute.contracts import AttachmentMetadata, ExecutionPlan, PlanNode
from neuroroute.planning.registry import ComponentRegistry


class PlanValidationError(ValueError):
    """Raised when an execution plan violates structural, schema, or capability rules."""


def validate_plan(
    plan: ExecutionPlan,
    registry: ComponentRegistry,
    *,
    available_inputs: set[str] | None = None,
    attachments: list[AttachmentMetadata] | None = None,
    require_verify: bool = True,
) -> list[PlanNode]:
    """Validate a plan and return nodes in topological execution order."""
    if not plan.nodes:
        raise PlanValidationError("Execution plan must contain at least one node.")

    nodes_by_id: dict[str, PlanNode] = {}
    for node in plan.nodes:
        if not node.id or not node.id.strip():
            raise PlanValidationError("Plan node id must not be empty.")
        if node.id in nodes_by_id:
            raise PlanValidationError(f"Duplicate plan node id: '{node.id}'.")
        if not registry.has(node.component):
            raise PlanValidationError(f"Unregistered component '{node.component}' in node '{node.id}'.")
        nodes_by_id[node.id] = node

    # Check missing dependencies and cycles via Kahn's algorithm.
    in_degree: dict[str, int] = {node.id: 0 for node in plan.nodes}
    dependents: dict[str, list[str]] = {node.id: [] for node in plan.nodes}
    for node in plan.nodes:
        for dep in node.depends_on:
            if dep == node.id:
                raise PlanValidationError(f"Node '{node.id}' cannot depend on itself.")
            if dep not in nodes_by_id:
                raise PlanValidationError(
                    f"Node '{node.id}' depends on missing node '{dep}'."
                )
            in_degree[node.id] += 1
            dependents[dep].append(node.id)

    queue = [node.id for node in plan.nodes if in_degree[node.id] == 0]
    ordered_ids: list[str] = []
    while queue:
        current = queue.pop(0)
        ordered_ids.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(ordered_ids) != len(plan.nodes):
        raise PlanValidationError("Execution plan contains a dependency cycle.")

    # Check input/output schema compatibility and attachment constraints.
    request_inputs = set(available_inputs or {"prompt"})
    att_list = attachments or []
    if any(a.modality == "image" for a in att_list):
        request_inputs.add("image_attachments")
    if any(a.modality == "audio" for a in att_list):
        request_inputs.add("audio_attachments")

    node_outputs: dict[str, set[str]] = {}
    for node_id in ordered_ids:
        node = nodes_by_id[node_id]
        spec = registry.get(node.component)
        assert spec is not None

        inherited_outputs = set(request_inputs)
        for dep in node.depends_on:
            inherited_outputs |= node_outputs[dep]

        missing_inputs = spec.required_inputs - inherited_outputs
        if missing_inputs:
            raise PlanValidationError(
                f"Node '{node.id}' ({node.component}) missing required inputs: {sorted(missing_inputs)}."
            )

        if node.component == "extract_image" and "image_attachments" not in inherited_outputs:
            raise PlanValidationError(f"Node '{node.id}' requires an image attachment.")
        if node.component == "transcribe" and "audio_attachments" not in inherited_outputs:
            raise PlanValidationError(f"Node '{node.id}' requires an audio attachment.")

        node_outputs[node_id] = set(inherited_outputs) | set(spec.outputs)

    if require_verify and not any(n.component == "verify" for n in plan.nodes):
        raise PlanValidationError("Execution plan must include at least one 'verify' node.")

    return [nodes_by_id[nid] for nid in ordered_ids]
