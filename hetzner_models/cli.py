"""Command-line interface.

Discover the models served by a Hetzner Inference endpoint and emit the
matching Hermes ``providers:`` entry — standalone YAML, or merged into an
existing ``config.yaml`` (read-only; the merged config is written to
``--out`` or stdout, never back over the source file).
"""

import argparse
import os
import sys

try:
    import yaml
except ImportError:  # pragma: no cover - environment guard
    yaml = None

from .catalog import build_catalog, pick_default_model
from .discover import fetch_models
from .provider import (DEFAULT_KEY, DEFAULT_KEY_ENV, DEFAULT_NAME,
                       assert_no_secrets, build_provider_entry,
                       merge_into_providers, to_yaml)


def _load_dotenv(path):
    """Minimal ``.env`` loader: ``KEY=VALUE`` lines, ``#`` comments, no
    interpolation. Existing environment variables win."""
    if not path or not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def build_parser():
    parser = argparse.ArgumentParser(
        prog="hetzner-models",
        description="Discover Hetzner Inference models and generate the "
                    "matching Hermes Agent providers: entry.")
    parser.add_argument("--base-url", default=None,
                        help="endpoint base URL (default: $HETZNER_API)")
    parser.add_argument("--api-key", default=None,
                        help="API key used for discovery (default: $%s); "
                             "never written to the output" % DEFAULT_KEY_ENV)
    parser.add_argument("--key-env", default=DEFAULT_KEY_ENV,
                        help="env var name the Hermes entry references "
                             "(default: %s)" % DEFAULT_KEY_ENV)
    parser.add_argument("--provider-key", default=DEFAULT_KEY,
                        help="key under providers: in config.yaml "
                             "(default: %s)" % DEFAULT_KEY)
    parser.add_argument("--name", default=DEFAULT_NAME,
                        help="display name for the provider entry")
    parser.add_argument("--default-model", default=None,
                        help="pin a default model (default: largest "
                             "non-embedding context)")
    parser.add_argument("--existing-config", default=None,
                        help="existing Hermes config.yaml to merge into "
                             "(read-only)")
    parser.add_argument("--out", default=None,
                        help="write YAML here (default: stdout)")
    parser.add_argument("--env-file", default=None,
                        help=".env file to load (defaults: ./.env, then "
                             "$HERMES_HOME/.env)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if yaml is None:
        print("error: PyYAML is required (pip install hermes-hetzner-models)",
              file=sys.stderr)
        return 2

    env_candidates = [args.env_file,
                      os.path.join(os.getcwd(), ".env"),
                      os.path.join(os.environ.get("HERMES_HOME", ""), ".env")]
    for path in env_candidates:
        if path:
            _load_dotenv(path)

    base_url = (args.base_url or os.environ.get("HETZNER_API", "")).strip()
    api_key = (args.api_key or os.environ.get(args.key_env, "")).strip()
    if not base_url:
        print("error: base URL missing (use --base-url or set HETZNER_API)",
              file=sys.stderr)
        return 2
    if not api_key:
        print("error: API key missing (use --api-key or set %s)" % args.key_env,
              file=sys.stderr)
        return 2

    try:
        models = fetch_models(base_url, api_key)
    except Exception as exc:  # DiscoverError and transport errors
        print("error: %s" % exc, file=sys.stderr)
        return 1

    catalog = build_catalog(models)
    default_model = args.default_model or pick_default_model(models)
    entry = build_provider_entry(name=args.name, base_url=base_url,
                                 key_env=args.key_env,
                                 default_model=default_model,
                                 catalog=catalog)

    if args.existing_config:
        try:
            with open(args.existing_config, "r", encoding="utf-8") as handle:
                config = yaml.safe_load(handle) or {}
        except OSError as exc:
            print("error: cannot read %s: %s" % (args.existing_config, exc),
                  file=sys.stderr)
            return 2
        except yaml.YAMLError as exc:
            print("error: invalid YAML in %s: %s" % (args.existing_config, exc),
                  file=sys.stderr)
            return 2
        if not isinstance(config, dict):
            print("error: %s is not a YAML mapping" % args.existing_config,
                  file=sys.stderr)
            return 2
        providers = config.get("providers") or {}
        providers, landed = merge_into_providers(providers, args.provider_key,
                                                 entry)
        config["providers"] = providers
        output = to_yaml(config)
    else:
        providers, landed = merge_into_providers(None, args.provider_key,
                                                 entry)
        output = to_yaml(providers)

    try:
        assert_no_secrets(output, secrets=[api_key])
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(output)
        print("wrote %s (provider key: %s, models: %d)"
              % (args.out, landed, len(catalog)))
    else:
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
