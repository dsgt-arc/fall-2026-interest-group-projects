"""Experiment-matrix configuration for the evaluation harness."""

import json
import re
from dataclasses import dataclass, fields
from pathlib import Path

from clef_rag.config import CHAT_MODELS, EMBED_MODEL
from clef_rag.harness.cache import digest
from clef_rag.retrieve import RetrieverSettings

PRIMARY_K: int = 6


@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding model and Matryoshka truncation; None keeps the full dimension."""

    model: str = EMBED_MODEL
    dimensions: int | None = None

    def __post_init__(self) -> None:
        if self.model != EMBED_MODEL:
            raise ValueError(f"Embedding model not allowed: {self.model}")
        if self.dimensions is not None and not 1 <= self.dimensions <= 768:
            raise ValueError("Embedding dimensions must be between 1 and 768.")

    @property
    def slug(self) -> str:
        return "full" if self.dimensions is None else f"dim-{self.dimensions}"


@dataclass(frozen=True)
class SystemConfig:
    """One arm of the experiment: an embedding configuration plus retriever settings.

    Args:
        name: Unique, filename-safe system name.
        embedding: Embedding configuration; systems sharing one share an index.
        retriever: Retriever settings.
        generation: Whether to generate and judge answers for this system. Negative
            controls typically disable it.
    """

    name: str
    embedding: EmbeddingConfig
    retriever: RetrieverSettings
    generation: bool = True

    @property
    def is_control(self) -> bool:
        return self.retriever.shuffle

    def fingerprint(self) -> str:
        """Identify what the system computes, independent of its display name."""
        return digest(
            {
                "embedding": {
                    "model": self.embedding.model,
                    "dimensions": self.embedding.dimensions,
                },
                "retriever": self.retriever.as_dict(),
            }
        )


@dataclass(frozen=True)
class HarnessConfig:
    path: Path
    baseline: str
    data_dir: Path
    index_dir: Path
    retrieval_questions: Path
    generation_questions: Path
    generator: str
    judge: str
    cutoffs: tuple[int, ...]
    depths: tuple[int, ...]
    deep_candidates: int
    permutations: int
    seed: int
    systems: tuple[SystemConfig, ...]

    def system(self, name: str) -> SystemConfig:
        return next(s for s in self.systems if s.name == name)

    def as_dict(self) -> dict:
        return json.loads(self.path.read_text())


def strict(cls: type, data: dict, where: str) -> dict:
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    return data


def load_config(path: Path, root: Path) -> HarnessConfig:
    """Load and validate a harness configuration.

    Args:
        path: Configuration JSON file.
        root: Directory that relative paths inside the configuration resolve against.

    Raises:
        ValueError: If a key is unknown, a model is not permitted, the generator and
            judge are the same model, system names repeat, or the baseline is missing.
    """
    data = json.loads(path.read_text())
    systems = []
    for raw in data.pop("systems"):
        where = f"system {raw.get('name', '?')}"
        strict(SystemConfig, raw, where)
        embedding = EmbeddingConfig(
            **strict(EmbeddingConfig, raw.get("embedding", {}), where)
        )
        retriever = RetrieverSettings(
            **strict(RetrieverSettings, raw.get("retriever", {}), where)
        )
        if not re.fullmatch(r"[A-Za-z0-9._-]+", raw["name"]):
            raise ValueError(f"{where}: names may use letters, digits, '.', '_', '-'")
        systems.append(
            SystemConfig(raw["name"], embedding, retriever, raw.get("generation", True))
        )
    names = [s.name for s in systems]
    if len(set(names)) != len(names):
        raise ValueError("System names must be unique.")
    allowed = {f.name for f in fields(HarnessConfig)} - {"path", "systems"}
    if set(data) - allowed:
        raise ValueError(f"Unknown configuration keys {sorted(set(data) - allowed)}")
    config = HarnessConfig(
        path=path,
        baseline=data["baseline"],
        data_dir=root / data.get("data_dir", "data"),
        index_dir=root / data.get("index_dir", "index"),
        retrieval_questions=root / data["retrieval_questions"],
        generation_questions=root / data["generation_questions"],
        generator=data["generator"],
        judge=data["judge"],
        cutoffs=tuple(sorted(set(data.get("cutoffs", [1, 3, 6])))),
        depths=tuple(sorted(set(data.get("depths", [20, 50, 100])))),
        deep_candidates=data.get("deep_candidates", 200),
        permutations=data.get("permutations", 10000),
        seed=data.get("seed", 2026),
        systems=tuple(systems),
    )
    if config.baseline not in names:
        raise ValueError(f"Baseline {config.baseline!r} is not a configured system.")
    if config.system(config.baseline).is_control:
        raise ValueError("The baseline cannot be a negative control.")
    for model in (config.generator, config.judge):
        if model not in CHAT_MODELS:
            raise ValueError(f"Model not allowed: {model}. Choose from {CHAT_MODELS}.")
    if config.generator == config.judge:
        raise ValueError("The judge must be a different model from the generator.")
    if PRIMARY_K not in config.cutoffs:
        raise ValueError(f"cutoffs must include the primary cutoff {PRIMARY_K}.")
    if config.deep_candidates < max(config.depths):
        raise ValueError("deep_candidates must be at least the largest depth.")
    return config
