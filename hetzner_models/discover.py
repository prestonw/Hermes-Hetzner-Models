"""Fetch the model catalog from a Hetzner Inference endpoint.

Hetzner Inference exposes an OpenAI-compatible ``/v1/models`` endpoint::

    GET {base_url}/models
    Authorization: Bearer <api-key>

The response is ``{"object": "list", "data": [...]}`` (a bare list is also
accepted). Each entry carries the wire ``id`` and, where the endpoint
publishes it, ``max_model_len``.
"""

import json
import ssl
import subprocess
import urllib.error
import urllib.request

from .errors import DiscoverError

DEFAULT_TIMEOUT = 30.0
_ERROR_BODY_LIMIT = 200


class _SSLCertFallback(Exception):
    """Internal: certificate verification failed; retry via curl."""


def _urllib_get(url, headers, timeout):
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, body
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ssl.SSLError):
            # Some hosts ship without the CA bundle for the endpoint; curl
            # uses the system store and is the documented fallback.
            raise _SSLCertFallback(str(reason))
        raise DiscoverError("request to %s failed: %s" % (url, reason))


def _curl_get(url, headers, timeout):
    cmd = ["curl", "-sS", "--max-time", str(int(timeout)),
           "--write-out", "\n%{http_code}"]
    for key, value in headers.items():
        cmd.extend(["-H", "%s: %s" % (key, value)])
    cmd.extend(["--", url])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout + 5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DiscoverError("curl request to %s failed: %s" % (url, exc))
    body, _, status_line = proc.stdout.rpartition("\n")
    try:
        status = int(status_line.strip())
    except ValueError:
        raise DiscoverError("curl request to %s failed: %s"
                            % (url, proc.stderr.strip() or "bad status"))
    return status, body


def _default_http_get(url, headers, timeout=DEFAULT_TIMEOUT):
    """Perform a GET and return ``(status_code, body_text)``.

    Tries ``urllib`` first and falls back to ``curl`` when certificate
    verification fails (hosts without the endpoint's CA chain).
    """
    try:
        return _urllib_get(url, headers, timeout)
    except _SSLCertFallback:
        return _curl_get(url, headers, timeout)


def http_get(url, headers, timeout=DEFAULT_TIMEOUT):
    """Public GET helper (see :func:`_default_http_get`)."""
    return _default_http_get(url, headers, timeout)


def _short(body):
    body = (body or "").strip()
    return body if len(body) <= _ERROR_BODY_LIMIT else body[:_ERROR_BODY_LIMIT] + "..."


def fetch_models(base_url, api_key, http_get=None, timeout=DEFAULT_TIMEOUT):
    """Fetch and normalize the model list from ``{base_url}/models``.

    Returns a list of ``{"id": str, "raw": dict}`` in endpoint order.
    Entries without an ``id`` are skipped.

    Raises :class:`DiscoverError` on missing inputs, non-200 responses,
    invalid JSON, or an unexpected payload shape.
    """
    if not base_url:
        raise DiscoverError("base_url is required")
    if not api_key:
        raise DiscoverError("api_key is required (set the key env var)")

    url = base_url.rstrip("/") + "/models"
    get = http_get or _default_http_get
    headers = {
        "Authorization": "Bearer " + api_key,
        "Accept": "application/json",
    }
    status, body = get(url, headers, timeout)
    if status != 200:
        raise DiscoverError("models endpoint returned HTTP %d: %s"
                            % (status, _short(body)), status=status)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise DiscoverError("models endpoint returned invalid JSON: %s" % exc)

    if isinstance(payload, list):
        data = payload
    elif isinstance(payload, dict):
        data = payload.get("data")
        if not isinstance(data, list):
            raise DiscoverError("unexpected models payload: missing 'data' list")
    else:
        raise DiscoverError("unexpected models payload type: %s"
                            % type(payload).__name__)

    models = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "").strip()
        if not model_id:
            continue
        models.append({"id": model_id, "raw": entry})
    return models
