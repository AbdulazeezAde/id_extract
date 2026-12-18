from idextract.runtime.model_manifest import resolve_model_dir
from idextract.semantics.embedding_cache import EmbeddingCache
from idextract.semantics.encoder import SemanticEncoder, cosine_similarity
from idextract.semantics.label_candidates import classify_label
from idextract.semantics.ontology import ONTOLOGY


def test_embedding_cache_covers_ontology_fields() -> None:
    cache = EmbeddingCache()
    cache.load()

    assert set(cache.field_vectors) == set(ONTOLOGY)
    assert all(len(vector) == 64 for vector in cache.field_vectors.values())


def test_label_classifier_uses_cached_semantic_similarity() -> None:
    field_id, score = classify_label("birth date")

    assert field_id == "date_of_birth"
    assert score >= 0.72


def test_semantic_onnx_artifact_is_registered_and_used() -> None:
    model_dir = resolve_model_dir("semantic_hashing_encoder")
    assert (model_dir / "semantic_hashing_encoder.onnx").exists()
    assert (model_dir / "metadata.json").exists()

    onnx_encoder = SemanticEncoder(use_onnx=True)
    fallback_encoder = SemanticEncoder(use_onnx=False)
    text = "document number"

    onnx_vector = onnx_encoder.encode([text])[0]
    fallback_vector = fallback_encoder.encode([text])[0]

    assert cosine_similarity(onnx_vector, fallback_vector) > 0.999
