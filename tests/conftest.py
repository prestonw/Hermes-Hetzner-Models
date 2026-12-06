import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Fake key: safe to commit, realistic shape (Hetzner inference tokens).
FAKE_KEY = "hit_test-key-0123456789abcdef"

MODELS_DATA = [
    {"id": "z-ai/glm-5.3", "object": "model", "owned_by": "hetzner",
     "max_model_len": 1048576},
    {"id": "z-ai/glm-5.3-flash", "object": "model", "owned_by": "hetzner",
     "max_model_len": 1048576},
    {"id": "Aleph-Alpha/Kolibri-1", "object": "model", "owned_by": "hetzner",
     "max_model_len": 262144},
    {"id": "BAAI/bge-m3", "object": "model", "owned_by": "hetzner",
     "max_model_len": 8192},
]


def fake_http(payload=None, status=200, body=None):
    """Build a ``http_get``-compatible fake: (url, headers, timeout) ->
    (status, body)."""

    def _get(url, headers, timeout=None):
        if body is not None:
            return status, body
        if payload is not None:
            return status, json.dumps(payload)
        return status, json.dumps({"object": "list", "data": MODELS_DATA})

    return _get


@pytest.fixture
def fake_models_http():
    return fake_http()
