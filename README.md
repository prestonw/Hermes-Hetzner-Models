# Hermes-Hetzner-Models

Discover the models served by [Hetzner Inference](https://experiments.hetzner.com/docs/inference)
(OpenAI-compatible API) and generate the matching **Hermes Agent** `providers:`
entry — all models, per-model context lengths, and no secrets in the config.

This is the project behind the `Hetzner Inference` provider used on the
`white` host: endpoint catalog discovery, Hermes integration, and the
integration pitfalls, packaged with an offline unit-test suite.

## How it works

```
hetzner-models
  1. GET {base_url}/models          (Bearer auth, OpenAI-compatible)
  2. normalize -> {id, context_length}   (context from max_model_len)
  3. emit a Hermes providers: entry   (key_env reference, never a literal key)
```

Live output from the real endpoint (2026-12-06):

```yaml
hetzner-inference:
  name: Hetzner Inference
  base_url: https://inference.hetzner.com/v1
  key_env: HETZNER
  model: z-ai/glm-5.3
  models:
    Aleph-Alpha/Kolibri-1:
      context_length: 262144
    BAAI/bge-m3:
      context_length: 8192
    baai/bge-m3:
      context_length: 8192
    z-ai/glm-5.3:
      context_length: 1048576
    z-ai/glm-5.3-flash:
      context_length: 1048576
    zai-org/GLM-5.3:
      context_length: 1048576
    zai-org/GLM-5.3-Flash:
      context_length: 1048576
  models_discovered: true
```

See [examples/providers.hetzner-inference.yaml](examples/providers.hetzner-inference.yaml)
for the exact file the tool generated.

## Setup

```bash
cp .env.example .env
# fill in:
#   HETZNER_API  = endpoint base URL   (https://inference.hetzner.com/v1)
#   HETZNER      = your Hetzner Inference API key
```

`HETZNER_API` carries the URL and `HETZNER` carries the key, both in `.env`
(the tool loads `.env` from the working directory or `$HERMES_HOME`
automatically).

## Usage

```bash
pip install -e .

# discover and print the entry
hetzner-models

# write it to a file
hetzner-models --out providers.yaml

# merge into an existing Hermes config.yaml (source file is never modified)
hetzner-models --existing-config ~/.hermes/config.yaml --out merged.yaml

# overrides
hetzner-models --provider-key hetzner-inference --name "Hetzner Inference" \
               --key-env HETZNER --default-model z-ai/glm-5.3-flash
```

Copy the resulting `providers:` section into your Hermes `config.yaml`,
then select the model in Hermes, e.g.:

```
/model hetzner-inference/z-ai/glm-5.3-flash
```

## Hermes integration notes (pitfalls, learned live)

- **Put the entry under the keyed `providers:` map, not the
  `custom_providers:` list.** models.dev already ships a built-in provider
  named `hetzner`, and provider-name normalization collapses alias-looking
  names (`hetzner-inference`, ...) onto it. A `custom_providers` list entry
  with such a name is shadowed by the built-in — it resolves with the
  built-in's key-env (`HETZNER_API_KEY`) and 401s on the new key. A keyed
  `providers.hetzner-inference` entry resolves *before* the built-in lookup
  and carries its own `key_env`.
- **Use `key_env`, never a literal `api_key`.** The key stays in `.env`;
  Hermes refuses persisted redacted credential values anyway.
- **`base_url` may be an env reference** — `base_url: ${HETZNER_API}` —
  which Hermes expands at load time, or a literal URL.
- **Hetzner publishes case-variant model ids** (`z-ai/glm-5.3` and
  `zai-org/GLM-5.3` are the same artifact). Both are valid wire ids, so the
  catalog keeps both; duplicates by exact id are collapsed.
- **Per-model authorization:** a Hetzner key can be scoped to a subset of
  models. A listed model answering `401 Unauthorized` on
  `/v1/chat/completions` means the key lacks that model, not an endpoint
  outage. (Observed: the Qwen models 401 on the `HETZNER` key while serving
  fine on a separate older inference key.)
- **TLS note:** some hosts lack the CA chain for `inference.hetzner.com`;
  the fetcher falls back to `curl` (system store) when `urllib` fails
  certificate verification.

## Tests

Fully offline — the HTTP layer is injected, no network, no real keys.

```bash
pip install -e '.[dev]'
pytest -q
```

## Project layout

```
hetzner_models/
  discover.py   GET /v1/models + normalization (urllib, curl fallback)
  catalog.py    id -> {context_length} catalog, default-model picking
  provider.py   providers: entry builder, URL-deduping merge, YAML, secret guard
  cli.py        hetzner-models command
tests/          offline unit tests for all four modules
examples/       YAML generated against the live endpoint
```

## Security

This repository is **public**. `.env` is gitignored; the tool refuses to
write any output that contains the API key value it was given (see
`assert_no_secrets` and its tests). Only `key_env` references appear in
generated config.

## License

MIT — see [LICENSE](LICENSE).
