"""Component registry declaring typed schemas, modalities, and cost metadata."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    description: str
    required_inputs: frozenset[str] = field(default_factory=frozenset)
    optional_inputs: frozenset[str] = field(default_factory=frozenset)
    outputs: frozenset[str] = field(default_factory=frozenset)
    supported_modalities: frozenset[str] = field(default_factory=lambda: frozenset({"text"}))
    invokes_model: bool = False
    estimated_model_calls: int = 0
    estimated_output_tokens: int = 0


class ComponentRegistry:
    """Registry of allowed computational components for NeuroRoute plans."""

    def __init__(self, specs: dict[str, ComponentSpec] | None = None) -> None:
        self._specs: dict[str, ComponentSpec] = dict(specs or {})

    def register(self, spec: ComponentSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> ComponentSpec | None:
        return self._specs.get(name)

    def has(self, name: str) -> bool:
        return name in self._specs

    def all_specs(self) -> dict[str, ComponentSpec]:
        return dict(self._specs)


def default_registry() -> ComponentRegistry:
    """Construct the standard NeuroRoute component registry."""
    registry = ComponentRegistry()
    registry.register(
        ComponentSpec(
            name="retrieve",
            description="Search a local knowledge collection for versioned evidence chunks.",
            required_inputs=frozenset({"prompt", "collection_id"}),
            outputs=frozenset({"evidence"}),
            supported_modalities=frozenset({"text"}),
            invokes_model=False,
        )
    )
    registry.register(
        ComponentSpec(
            name="web_search",
            description="Search the live web using Tavily for up-to-date evidence.",
            required_inputs=frozenset({"prompt"}),
            outputs=frozenset({"evidence"}),
            supported_modalities=frozenset({"text"}),
            invokes_model=False,
        )
    )
    registry.register(
        ComponentSpec(
            name="extract_image",
            description="Extract structured observations/text from image attachments.",
            required_inputs=frozenset({"image_attachments"}),
            optional_inputs=frozenset({"prompt"}),
            outputs=frozenset({"evidence", "image_findings"}),
            supported_modalities=frozenset({"image"}),
            invokes_model=True,
            estimated_model_calls=1,
            estimated_output_tokens=400,
        )
    )
    registry.register(
        ComponentSpec(
            name="transcribe",
            description="Transcribe audio attachments with timing metadata when supported.",
            required_inputs=frozenset({"audio_attachments"}),
            optional_inputs=frozenset({"prompt"}),
            outputs=frozenset({"evidence", "transcript"}),
            supported_modalities=frozenset({"audio"}),
            invokes_model=True,
            estimated_model_calls=1,
            estimated_output_tokens=400,
        )
    )
    registry.register(
        ComponentSpec(
            name="calculate",
            description="Evaluate a bounded arithmetic expression with the safe AST calculator.",
            required_inputs=frozenset({"prompt"}),
            optional_inputs=frozenset({"evidence"}),
            outputs=frozenset({"evidence", "calculation"}),
            supported_modalities=frozenset({"text"}),
            invokes_model=False,
        )
    )
    registry.register(
        ComponentSpec(
            name="generate",
            description="Generate an answer using a fast or strong hosted model role.",
            required_inputs=frozenset({"prompt"}),
            optional_inputs=frozenset({"evidence", "calculation", "image_findings", "transcript"}),
            outputs=frozenset({"answer"}),
            supported_modalities=frozenset({"text", "image", "audio"}),
            invokes_model=True,
            estimated_model_calls=1,
            estimated_output_tokens=700,
        )
    )
    registry.register(
        ComponentSpec(
            name="verify",
            description="Verify answer against evidence, arithmetic, and optional model checks.",
            required_inputs=frozenset({"prompt", "answer"}),
            optional_inputs=frozenset({"evidence", "calculation", "image_findings", "transcript"}),
            outputs=frozenset({"checks"}),
            supported_modalities=frozenset({"text", "image", "audio"}),
            invokes_model=False,
        )
    )
    return registry
