"""Shared HTTP helpers for the WeKnora Agent client."""

from __future__ import annotations

import posixpath
import urllib.parse
import urllib.request


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


NO_REDIRECT_OPENER = urllib.request.build_opener(NoRedirectHandler())


def normalize_base_url(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("base URL must be a string")
    try:
        parsed = urllib.parse.urlsplit(value.strip())
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid base URL") from exc
    if (
        parsed.scheme.lower() not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("invalid base URL")
    hostname = parsed.hostname.lower()
    if ":" in hostname:
        hostname = f"[{hostname}]"
    if (parsed.scheme.lower(), port) in (("http", 80), ("https", 443)):
        port = None
    netloc = hostname if port is None else f"{hostname}:{port}"
    normalized_path = posixpath.normpath("/" + parsed.path.lstrip("/"))
    if normalized_path == "/":
        normalized_path = ""
    return urllib.parse.urlunsplit((parsed.scheme.lower(), netloc, normalized_path, "", ""))
