from __future__ import annotations

from dataclasses import dataclass, field

from idextract.semantics.encoder import SemanticEncoder, Vector
from idextract.semantics.ontology import ONTOLOGY


@dataclass
class EmbeddingCache:
    encoder: SemanticEncoder = field(default_factory=SemanticEncoder)
    loaded: bool = False
    field_vectors: dict[str, Vector] = field(default_factory=dict)

    def load(self) -> None:
        if self.loaded:
            return
        self.encoder.load()
        for field_id, ontology_field in ONTOLOGY.items():
            vectors = self.encoder.encode(ontology_field.descriptions)
            if not vectors:
                continue
            dimensions = len(vectors[0])
            averaged = [
                sum(vector[index] for vector in vectors) / len(vectors)
                for index in range(dimensions)
            ]
            self.field_vectors[field_id] = averaged
        self.loaded = True


DEFAULT_EMBEDDING_CACHE = EmbeddingCache()
