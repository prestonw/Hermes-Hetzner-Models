from conftest import MODELS_DATA
from hetzner_models.catalog import build_catalog, pick_default_model


def models():
    return [{"id": m["id"], "raw": m} for m in MODELS_DATA]


def test_catalog_sorted_with_context():
    catalog = build_catalog(models())
    assert list(catalog) == sorted(catalog)
    assert catalog["z-ai/glm-5.3"] == {"context_length": 1048576}
    assert catalog["BAAI/bge-m3"] == {"context_length": 8192}


def test_catalog_omits_context_when_unpublished():
    catalog = build_catalog([{"id": "x/y", "raw": {}}])
    assert catalog == {"x/y": {}}


def test_catalog_dedupes_duplicate_ids():
    data = MODELS_DATA + [dict(MODELS_DATA[0])]
    catalog = build_catalog([{"id": m["id"], "raw": m} for m in data])
    assert len(catalog) == 4


def test_catalog_preserves_case_variants():
    catalog = build_catalog([
        {"id": "z-ai/glm-5.3", "raw": {}},
        {"id": "zai-org/GLM-5.3", "raw": {}},
    ])
    assert set(catalog) == {"z-ai/glm-5.3", "zai-org/GLM-5.3"}


def test_pick_default_prefers_explicit():
    assert pick_default_model(models(), prefer=["BAAI/bge-m3"]) == "BAAI/bge-m3"


def test_pick_default_prefers_missing_candidate_silently():
    assert pick_default_model(models(), prefer=["nope/none"]) == "z-ai/glm-5.3"


def test_pick_default_largest_non_embedding():
    assert pick_default_model(models()) == "z-ai/glm-5.3"


def test_pick_default_uses_embedding_only_when_nothing_else():
    only_embed = [{"id": "BAAI/bge-m3", "raw": {"max_model_len": 8192}}]
    assert pick_default_model(only_embed) == "BAAI/bge-m3"


def test_pick_default_empty():
    assert pick_default_model([]) is None
