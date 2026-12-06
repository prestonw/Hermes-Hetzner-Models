import textwrap

import pytest
import yaml

from conftest import FAKE_KEY, MODELS_DATA
from hetzner_models import cli


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("HETZNER_API", "HETZNER"):
        monkeypatch.delenv(var, raising=False)
    # keep the CLI from auto-loading a real Hermes .env on this host
    monkeypatch.delenv("HERMES_HOME", raising=False)
    yield


def fake_fetch(monkeypatch):
    captured = {}

    def _fetch(base_url, api_key, http_get=None, timeout=None):
        captured["base_url"] = base_url
        captured["api_key"] = api_key
        return [{"id": m["id"], "raw": m} for m in MODELS_DATA]

    monkeypatch.setattr(cli, "fetch_models", _fetch)
    return captured


def set_creds(monkeypatch):
    monkeypatch.setenv("HETZNER_API", "https://inference.hetzner.com/v1")
    monkeypatch.setenv("HETZNER", FAKE_KEY)


def test_cli_standalone_stdout(capsys, monkeypatch):
    captured = fake_fetch(monkeypatch)
    set_creds(monkeypatch)
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert FAKE_KEY not in out
    entry = yaml.safe_load(out)["hetzner-inference"]
    assert entry["key_env"] == "HETZNER"
    assert entry["base_url"] == "https://inference.hetzner.com/v1"
    assert entry["model"] == "z-ai/glm-5.3"
    assert set(entry["models"]) == {m["id"] for m in MODELS_DATA}
    assert captured == {"base_url": "https://inference.hetzner.com/v1",
                        "api_key": FAKE_KEY}


def test_cli_missing_base_url(capsys, monkeypatch):
    fake_fetch(monkeypatch)
    monkeypatch.setenv("HETZNER", FAKE_KEY)
    assert cli.main([]) == 2
    assert "HETZNER_API" in capsys.readouterr().err


def test_cli_missing_key(capsys, monkeypatch):
    fake_fetch(monkeypatch)
    monkeypatch.setenv("HETZNER_API", "https://inference.hetzner.com/v1")
    assert cli.main([]) == 2
    assert "HETZNER" in capsys.readouterr().err


def test_cli_merge_updates_existing_key_in_place(tmp_path, capsys, monkeypatch):
    fake_fetch(monkeypatch)
    config = tmp_path / "config.yaml"
    config.write_text(textwrap.dedent("""\
        model:
          default: Qwen3.8-27B
          provider: hetzner
        providers:
          hetzner-legacy:
            name: Old
            base_url: https://inference.hetzner.com/v1
            key_env: OLD_KEY
          opencode-free-bridge:
            base_url: http://127.0.0.1:4059/v1
        """))
    set_creds(monkeypatch)
    assert cli.main(["--existing-config", str(config)]) == 0
    loaded = yaml.safe_load(capsys.readouterr().out)
    assert loaded["model"]["default"] == "Qwen3.8-27B"
    legacy = loaded["providers"]["hetzner-legacy"]
    assert legacy["key_env"] == "HETZNER"
    assert legacy["models_discovered"] is True
    assert "hetzner-inference" not in loaded["providers"]
    assert loaded["providers"]["opencode-free-bridge"]["base_url"] == \
        "http://127.0.0.1:4059/v1"
    assert "OLD_KEY" in config.read_text()


def test_cli_merge_appends_when_no_url_match(tmp_path, capsys, monkeypatch):
    fake_fetch(monkeypatch)
    config = tmp_path / "config.yaml"
    config.write_text("providers:\n  other:\n    base_url: https://a.test/v1\n")
    set_creds(monkeypatch)
    assert cli.main(["--existing-config", str(config)]) == 0
    loaded = yaml.safe_load(capsys.readouterr().out)
    assert "hetzner-inference" in loaded["providers"]
    assert "other" in loaded["providers"]


def test_cli_writes_out_file_without_secret(tmp_path, monkeypatch):
    fake_fetch(monkeypatch)
    out = tmp_path / "providers.yaml"
    set_creds(monkeypatch)
    assert cli.main(["--out", str(out)]) == 0
    text = out.read_text()
    assert FAKE_KEY not in text
    assert yaml.safe_load(text)["hetzner-inference"]["key_env"] == "HETZNER"


def test_cli_env_file_loading(tmp_path, capsys, monkeypatch):
    fake_fetch(monkeypatch)
    (tmp_path / ".env").write_text(
        "HETZNER_API=https://inference.hetzner.com/v1\n"
        "HETZNER=%s\n" % FAKE_KEY)
    monkeypatch.chdir(tmp_path)
    assert cli.main([]) == 0
    loaded = yaml.safe_load(capsys.readouterr().out)
    assert "hetzner-inference" in loaded


def test_cli_discovery_error_exits_1(capsys, monkeypatch):
    from hetzner_models.errors import DiscoverError

    def broken(base_url, api_key, http_get=None, timeout=None):
        raise DiscoverError("models endpoint returned HTTP 401: unauthorized",
                            status=401)

    monkeypatch.setattr(cli, "fetch_models", broken)
    set_creds(monkeypatch)
    assert cli.main([]) == 1
    assert "HTTP 401" in capsys.readouterr().err
