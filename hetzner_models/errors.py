"""Exceptions for the hetzner_models package."""


class HetznerModelsError(Exception):
    """Base error for hetzner_models."""


class DiscoverError(HetznerModelsError):
    """Raised when the /v1/models endpoint cannot be fetched or parsed."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status
