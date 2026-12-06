"""Outbound HTTP plumbing shared by every transport and API client.

The destination policy and the user agent live here so the browser, the plain
HTTP reader, and the API clients cannot drift apart.
"""

import ipaddress
import socket
import threading
from collections.abc import Mapping, Sequence
from typing import Literal
from urllib.parse import SplitResult

import httpx

from app.urls import parse_http_url

DestinationError = Literal["invalid_url", "network_error", "blocked_destination"]

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36"
)
HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")

_shared_clients: dict[str, httpx.Client] = {}
_shared_clients_lock = threading.Lock()


def shared_client(
    client_name: str,
    *,
    timeout_s: float,
    headers: Mapping[str, str] | None = None,
) -> httpx.Client:
    """One memoised client per name, so connections are reused."""
    with _shared_clients_lock:
        client = _shared_clients.get(client_name)
        if client is None:
            client = httpx.Client(
                timeout=timeout_s, follow_redirects=True, headers=headers
            )
            _shared_clients[client_name] = client
        return client


def is_public_http_url(requested_url: str) -> bool:
    """True when the URL is absolute http(s) and resolves only to public IPs.

    The plain HTTP transport bypasses the browser's request interception, so it
    needs this guard of its own.
    """
    return url_allowed(requested_url, allow_private=False, host_cache={})


def url_allowed(
    requested_url: str, *, allow_private: bool, host_cache: dict[str, bool]
) -> bool:
    parsed_url = parse_http_url(requested_url)
    if parsed_url is None or parsed_url.hostname is None:
        return False
    return host_allowed(
        parsed_url.hostname, allow_private=allow_private, host_cache=host_cache
    )


def host_allowed(
    host: str, *, allow_private: bool, host_cache: dict[str, bool]
) -> bool:
    """Resolve once per fetch; a host that does not resolve is left to the transport."""
    if host in host_cache:
        return host_cache[host]
    resolved_addresses = resolve_host(host)
    if not resolved_addresses:
        return True
    host_is_public = _all_addresses_allowed(
        resolved_addresses, allow_private=allow_private
    )
    host_cache[host] = host_is_public
    return host_is_public


def initial_error(
    parsed_url: SplitResult, *, allow_private: bool
) -> DestinationError | None:
    """Resolve the host once: a DNS failure and a blocked address differ."""
    hostname = parsed_url.hostname
    if hostname is None:
        return "invalid_url"
    resolved_addresses = resolve_host(hostname)
    if not resolved_addresses:
        return "network_error"
    if _all_addresses_allowed(resolved_addresses, allow_private=allow_private):
        return None
    return "blocked_destination"


def _all_addresses_allowed(
    addresses: Sequence[str], *, allow_private: bool
) -> bool:
    return all(
        ip_allowed(address, allow_private=allow_private) for address in addresses
    )


def resolve_host(host: str) -> list[str]:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return [host]
    try:
        address_infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return []
    resolved_addresses: set[str] = set()
    for address_info in address_infos:
        ip_text = address_info[4][0]
        if isinstance(ip_text, str):
            resolved_addresses.add(ip_text)
    return list(resolved_addresses)


def ip_allowed(ip_text: str, *, allow_private: bool) -> bool:
    try:
        parsed_ip = ipaddress.ip_address(ip_text)
    except ValueError:
        return False
    if isinstance(parsed_ip, ipaddress.IPv6Address) and parsed_ip.ipv4_mapped is not None:
        parsed_ip = parsed_ip.ipv4_mapped
    if parsed_ip.is_link_local or parsed_ip.is_multicast or parsed_ip.is_reserved:
        return False
    return parsed_ip.is_global or (allow_private and parsed_ip.is_private)
