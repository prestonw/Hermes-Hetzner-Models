"""Discover Hetzner Inference models and generate Hermes Agent provider config.

The package is a thin, offline-testable pipeline:

    fetch_models()  ->  build_catalog()  ->  build_provider_entry()
    (GET /v1/models)   (id + context)      (Hermes providers: entry)
"""

__version__ = "0.1.0"
