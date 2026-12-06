import io
import json
import ssl
import urllib.error

import pytest

from conftest import FAKE_KEY, MODELS_DATA, fake_http
from hetzner_models.discover import fetch_models, http_get
from hetzner_models.errors import DiscoverError


def test_fetch_models_openai_envelope():
    models = fetch_models("https://inference.hetzner.com/v1", FAKE_KEY,
                          http_get=fake_http())
    assert [m["id"] for m in models] == [
        "z-ai/glm-5.3", "z-ai/glm-5.3-flash",
        "Aleph-Alpha/Kolibri-1", "BAAI/bge-m3"]
    assert models[0]["raw"]["max_model_len"] == 1048576


def test_fetch_models_bare_list_payload():
    models = fetch_models("https://example.test/v1", FAKE_KEY,
                          http_get=fake_http(payload=MODELS_DATA))
    assert len(models) == 4


def test_fetch_models_sends_bearer_and_correct_url():
    seen = {}

    def capture(url, headers, timeout=None):
        seen["url"] = url
        seen["headers"] = headers
        return 200, json.dumps({"data": []})

    fetch_models("https://inference.hetzner.com/v1/", FAKE_KEY,
                 http_get=capture)
    assert seen["url"] == "https://inference.hetzner.com/v1/models"
    assert seen["headers"]["Authorization"] == "Bearer " + FAKE_KEY


def test_fetch_models_http_error_carries_status():
    with pytest.raises(DiscoverError) as err:
        fetch_models("https://x.test", FAKE_KEY,
                     http_get=fake_http(status=401, body="unauthorized"))
    assert err.value.status == 401
    assert "HTTP 401" in str(err.value)


def test_fetch_models_invalid_json():
    with pytest.raises(DiscoverError, match="invalid JSON"):
        fetch_models("https://x.test", FAKE_KEY,
                     http_get=fake_http(status=200, body="{nope"))


def test_fetch_models_missing_data_key():
    with pytest.raises(DiscoverError, match="'data' list"):
        fetch_models("https://x.test", FAKE_KEY,
                     http_get=fake_http(payload={"object": "list"}))


def test_fetch_models_wrong_payload_type():
    with pytest.raises(DiscoverError, match="payload type"):
        fetch_models("https://x.test", FAKE_KEY,
                     http_get=fake_http(payload="just a string"))


def test_fetch_models_skips_entries_without_id():
    payload = {"data": [{"id": "a/b"}, {"owned_by": "hetzner"}, "junk"]}
    models = fetch_models("https://x.test", FAKE_KEY,
                          http_get=fake_http(payload=payload))
    assert [m["id"] for m in models] == ["a/b"]


def test_fetch_models_requires_inputs():
    with pytest.raises(DiscoverError, match="base_url"):
        fetch_models("", FAKE_KEY, http_get=fake_http())
    with pytest.raises(DiscoverError, match="api_key"):
        fetch_models("https://x.test", "", http_get=fake_http())


def test_ssl_cert_failure_falls_back_to_curl(monkeypatch):
    def boom(*args, **kwargs):
        raise urllib.error.URLError(ssl.SSLCertVerificationError())

    monkeypatch.setattr("hetzner_models.discover.urllib.request.urlopen",
                        boom)

    calls = {}

    class Proc:
        returncode = 0
        stdout = json.dumps({"data": MODELS_DATA}) + "\n200"
        stderr = ""

    def run(cmd, **kwargs):
        calls["cmd"] = cmd
        return Proc()

    monkeypatch.setattr("hetzner_models.discover.subprocess.run", run)
    models = fetch_models("https://inference.hetzner.com/v1", FAKE_KEY)
    assert len(models) == 4

    # regression: headers must be options (before "--"), never positional
    cmd = calls["cmd"]
    sep = cmd.index("--")
    assert "Authorization: Bearer " + FAKE_KEY in cmd[:sep]
    assert cmd[sep + 1:] == ["https://inference.hetzner.com/v1/models"]


def test_http_get_returns_error_body(monkeypatch):
    def boom(*args, **kwargs):
        raise urllib.error.HTTPError("u", 401, "unauthorized", {},
                                     io.BytesIO(b"nope"))

    monkeypatch.setattr("hetzner_models.discover.urllib.request.urlopen",
                        boom)
    status, body = http_get("https://x.test/models", {})
    assert status == 401
    assert body == "nope"
