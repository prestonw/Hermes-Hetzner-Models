"""Turn a raw model list into a Hermes provider catalog."""


def build_catalog(models):
    """Map model id -> metadata for a Hermes ``providers:`` entry.

    Only ids and ``context_length`` are kept. Ids are preserved exactly as
    the endpoint reports them — Hetzner publishes case variants of the same
    model (e.g. ``z-ai/glm-5.3`` and ``zai-org/GLM-5.3``) and both are valid
    wire ids, so both stay. Duplicate ids collapse to the first occurrence.
    The result is sorted by id for deterministic output.
    """
    catalog = {}
    for model in models:
        model_id = model["id"]
        if model_id in catalog:
            continue
        meta = {}
        raw = model.get("raw") or {}
        max_len = raw.get("max_model_len")
        if isinstance(max_len, int) and max_len > 0:
            meta["context_length"] = max_len
        catalog[model_id] = meta
    return {model_id: catalog[model_id] for model_id in sorted(catalog)}


def _context(model):
    raw = model.get("raw") or {}
    max_len = raw.get("max_model_len")
    return max_len if isinstance(max_len, int) else 0


def pick_default_model(models, prefer=()):
    """Choose the provider's default model id.

    Order: an explicit ``prefer`` match, then the non-embedding model with
    the largest published context (embedding-only models such as ``bge-m3``
    are skipped when other candidates exist), then the first model.
    Returns ``None`` for an empty list.
    """
    if not models:
        return None
    ids = [model["id"] for model in models]
    for candidate in prefer:
        if candidate in ids:
            return candidate
    pool = [m for m in models if "embed" not in m["id"].lower()] or list(models)
    best = max(pool, key=_context)
    return best["id"]
