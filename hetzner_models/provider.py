"""Build and merge Hermes ``providers:`` entries for the discovered catalog.

The entry is written with a ``key_env`` reference to an environment variable
— never a literal API key. ``base_url`` may be a literal URL or an
unexpanded ``${ENV_VAR}`` reference (Hermes expands it at load time).
"""

import yaml

DEFAULT_NAME = "Hetzner Inference"
DEFAULT_KEY = "hetzner-inference"
DEFAULT_KEY_ENV = "HETZNER"

_MIN_SECRET_LEN = 8


def build_provider_entry(name=DEFAULT_NAME, base_url=None, key_env=DEFAULT_KEY_ENV,
                         default_model=None, catalog=None, models_discovered=True):
    """Return a Hermes ``providers:`` entry dict.

    ``model`` is omitted when ``default_model`` is not given, so the entry
    does not pin a model the endpoint may not serve.
    """
    if not base_url:
        raise ValueError("base_url is required")
    if not key_env:
        raise ValueError("key_env is required: the API key itself must "
                         "stay in the environment, never in config")
    entry = {
        "name": name or DEFAULT_NAME,
        "base_url": base_url,
        "key_env": key_env,
    }
    if default_model:
        entry["model"] = default_model
    entry["models"] = dict(catalog or {})
    entry["models_discovered"] = bool(models_discovered)
    return entry


def _url_key(url):
    return str(url or "").strip().lower().rstrip("/")


def merge_into_providers(providers, provider_key, entry):
    """Insert or update ``provider_key`` in a Hermes ``providers:`` mapping.

    Entries are deduped by base URL (case-insensitive, trailing slash
    ignored): if another key already points at the same endpoint, it is
    updated in place. The input mapping is not mutated.

    Returns ``(new_mapping, resolved_key)``.
    """
    providers = dict(providers or {})
    incoming = _url_key(entry.get("base_url"))
    for key, existing in list(providers.items()):
        if isinstance(existing, dict) and _url_key(existing.get("base_url")) == incoming:
            merged = dict(existing)
            merged.update(entry)
            providers[key] = merged
            return providers, key
    providers[provider_key] = dict(entry)
    return providers, provider_key


def to_yaml(obj):
    """Deterministic YAML for provider mappings (or a full config)."""
    return yaml.safe_dump(obj, default_flow_style=False, sort_keys=False, width=1000)


def assert_no_secrets(text, secrets=()):
    """Refuse to emit output that contains a real credential value.

    ``secrets`` are candidate secret strings (e.g. the API key used for
    discovery); short or empty values are ignored.
    """
    for secret in secrets:
        if secret and len(secret) >= _MIN_SECRET_LEN and secret in text:
            raise ValueError("refusing to write output: it contains a "
                             "credential value")
