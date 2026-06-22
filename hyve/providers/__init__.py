from hyve.providers.base import CircuitSpec, ModelBundle, PromptMeta
from hyve.providers.byo_model import BYOModelProvider
from hyve.providers.interpbench import InterpBenchProvider


def get_provider(spec: dict):
    """Resolve a circuit spec to a provider without loading model weights.

    spec is a dict with spec["task"]["provider"] naming the provider. For the
    InterpBench benchmark, run.py builds a minimal spec from --case_id.
    """
    provider_name = spec["task"]["provider"]
    if provider_name == "interpbench":
        return InterpBenchProvider(int(spec["task"]["model"]))
    if provider_name == "byo":
        return BYOModelProvider(spec)
    raise ValueError(f"unknown provider: {provider_name!r}")


__all__ = [
    "CircuitSpec",
    "ModelBundle",
    "PromptMeta",
    "BYOModelProvider",
    "InterpBenchProvider",
    "get_provider",
]
