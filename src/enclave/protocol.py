"""Length-prefixed binary protocol between the host-side server and the
in-enclave worker process.

Both sides exchange packets of the form::

    [4 bytes uint32 LE: total payload length]
    [4 bytes uint32 LE: header JSON length]
    [N bytes:           header JSON (UTF-8)]
    [M bytes:           optional binary blob, M = total - 4 - N]

Synchronous, blocking, single-shot per request. The worker handles one
client at a time; on the server side a threading.Lock guards the socket
when multiple uvicorn threads share a single EnclaveClient instance.
"""
from __future__ import annotations

import json
import socket
import struct
from typing import Any


_LEN_FMT = "<I"
_LEN_SIZE = struct.calcsize(_LEN_FMT)


class ProtocolError(Exception):
    """Wire-level protocol failure: short read, malformed framing, etc."""


def _pack_uint32(n: int) -> bytes:
    return struct.pack(_LEN_FMT, n)


def _unpack_uint32(b: bytes) -> int:
    (n,) = struct.unpack(_LEN_FMT, b)
    return n


def read_exact(sock: socket.socket, n: int) -> bytes:
    """Block until exactly ``n`` bytes are read, or raise ProtocolError."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ProtocolError(
                f"socket closed after {len(buf)} of {n} bytes"
            )
        buf.extend(chunk)
    return bytes(buf)


def _encode_packet(header: dict[str, Any], blob: bytes) -> bytes:
    header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
    inner_len = _LEN_SIZE + len(header_bytes) + len(blob)
    return (
        _pack_uint32(inner_len)
        + _pack_uint32(len(header_bytes))
        + header_bytes
        + blob
    )


def _decode_packet(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    inner_len = _unpack_uint32(read_exact(sock, _LEN_SIZE))
    header_len = _unpack_uint32(read_exact(sock, _LEN_SIZE))
    if header_len < 0 or header_len + _LEN_SIZE > inner_len:
        raise ProtocolError(
            f"header_len={header_len} inconsistent with inner_len={inner_len}"
        )
    header_bytes = read_exact(sock, header_len)
    blob_len = inner_len - _LEN_SIZE - header_len
    blob = read_exact(sock, blob_len) if blob_len > 0 else b""
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"bad header JSON: {e}") from e
    if not isinstance(header, dict):
        raise ProtocolError(f"header must be a JSON object, got {type(header)}")
    return header, blob


def send_request(
    sock: socket.socket, op: str, header_extra: dict[str, Any] | None = None,
    blob: bytes = b"",
) -> None:
    header: dict[str, Any] = {"op": op}
    if header_extra:
        header.update(header_extra)
    sock.sendall(_encode_packet(header, blob))


def recv_request(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    header, blob = _decode_packet(sock)
    if "op" not in header:
        raise ProtocolError("request missing 'op' field")
    return header, blob


def send_response(
    sock: socket.socket, header: dict[str, Any], blob: bytes = b"",
) -> None:
    if "status" not in header:
        header = dict(header, status="ok")
    sock.sendall(_encode_packet(header, blob))


def send_error(sock: socket.socket, message: str) -> None:
    sock.sendall(_encode_packet({"status": "error", "message": message}, b""))


def recv_response(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    header, blob = _decode_packet(sock)
    status = header.get("status", "ok")
    if status != "ok":
        raise ProtocolError(
            f"worker returned status={status!r}: {header.get('message', '')}"
        )
    return header, blob
