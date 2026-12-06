import pytest
import yaml

from conftest import FAKE_KEY
from hetzner_models.provider import (assert_no_secrets, build_provider_entry,
                                     merge_into_providers, to_yaml)


def make_entry(**kwargs):
    base = dict(base_url="https://inference.hetzner.com/v1",
                catalog={"a/b": {"context_length": 100}, "c/d": {}})
    base.update(kwargs)
    return build_provider_entry(**base)


def test_entry_shape():
    entry = make_entry(default_model="a/b")
    assert set(entry) == {"name", "base_url", "key_env", "model", "models",
                          "models_discovered"}
    assert entry["name"] == "Hetzner Inference"
    assert entry["key_env"] == "HETZNER"
    assert entry["model"] == "a/b"
    assert entry["models_discovered"] is True


def test_entry_omits_model_without_default():
    entry = make_entry()
    assert "model" not in entry


def test_entry_requires_base_url_and_key_env():
    with pytest.raises(ValueError, match="base_url"):
        make_entry(base_url=None)
    with pytest.raises(ValueError, match="key_env"):
        make_entry(key_env=None)


def test_entry_env_ref_base_url_preserved():
    entry = make_entry(base_url="${HETZNER_API}")
    assert entry["base_url"] == "${HETZNER_API}"


def test_merge_appends_new_key():
    providers, key = merge_into_providers(
        {"other": {"base_url": "https://a.test/v1"}},
        "hetzner-inference", make_entry())
    assert key == "hetzner-inference"
    assert set(providers) == {"other", "hetzner-inference"}


def test_merge_updates_in_place_by_url_case_and_slash():
    existing = {"hetzner-legacy": {"name": "old",
                                   "base_url": "https://inference.HETZNER.com/V1/"}}
    providers, key = merge_into_providers(existing, "hetzner-inference",
                                          make_entry())
    assert key == "hetzner-legacy"
    assert set(providers) == {"hetzner-legacy"}
    assert providers["hetzner-legacy"]["key_env"] == "HETZNER"
    assert "hetzner-inference" not in providers


def test_merge_does_not_mutate_input():
    existing = {"k": {"base_url": "https://a.test/v1", "models": {}}}
    merge_into_providers(existing, "hetzner-inference", make_entry())
    assert existing == {"k": {"base_url": "https://a.test/v1", "models": {}}}


def test_to_yaml_roundtrip_and_env_ref():
    providers, _ = merge_into_providers(
        None, "hetzner-inference",
        make_entry(base_url="${HETZNER_API}", default_model="a/b"))
    text = to_yaml(providers)
    assert "${HETZNER_API}" in text
    loaded = yaml.safe_load(text)
    assert loaded["hetzner-inference"]["key_env"] == "HETZNER"
    assert loaded["hetzner-inference"]["models"]["a/b"] == {
        "context_length": 100}


def test_assert_no_secrets_blocks_key_leak():
    leaked = to_yaml({"k": {"api_key": FAKE_KEY}})
    with pytest.raises(ValueError, match="credential"):
        assert_no_secrets(leaked, secrets=[FAKE_KEY])
    clean = to_yaml({"k": {"key_env": "HETZNER"}})
    assert_no_secrets(clean, secrets=[FAKE_KEY])


def test_assert_no_secrets_ignores_short_and_empty():
    assert_no_secrets("short ok", secrets=["abc", ""])
