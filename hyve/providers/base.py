from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, field

# A provider returns this. Resolving a circuit stays cheap (.spec, .prompt_meta).
# .load_model_bundle() loads the actual model only when a run needs it.
#
# model: transformer_lens HookedTransformer
# tokenize(sequences) -> LongTensor[batch, seq]
# decode(logits) -> task-semantic values, BOS excluded by convention
ModelBundle = namedtuple("ModelBundle", "model tokenize decode")


# Track-specific prose that fills slots in the prompt templates. arch_facts
# describes the target model. tokenizer_doc, decode_doc, and metric_doc document
# the tokenize/decode/metric_fn helpers. agentic_notes is any extra per-track
# guidance, empty when there is none. is_categorical flags categorical-output tasks.
@dataclass
class PromptMeta:
    arch_facts: str
    tokenizer_doc: str
    decode_doc: str
    metric_doc: str
    agentic_notes: str
    is_categorical: bool


@dataclass
class CircuitSpec:
    task_id: str
    task_description: str
    examples: list = field(default_factory=list)
    components: list = field(default_factory=list)
    model_ref: str = ""
    provider: str = ""

    @property
    def all_components(self) -> list:
        return [c["id"] for c in self.components]
