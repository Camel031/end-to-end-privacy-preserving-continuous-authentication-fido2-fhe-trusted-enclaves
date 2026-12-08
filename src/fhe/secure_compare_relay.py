"""Host-relayed multi-round driver for the Solution 2 secure comparison.

In deployment the enclave (KeyHolder) and the server (Initiator) are separate
processes with NO direct socket; the host relays the protocol messages between
them. The TNO ``perform_secure_comparison`` is an interactive coroutine, but the
enclave worker is a single-connection request/response op-server, so its half of
the protocol must survive across several RPC ops.

``RelaySession`` bridges the gap: it runs one party's coroutine in a worker
thread behind a queue-backed communicator, exposing a synchronous step API
(``start`` / ``deliver`` / ``pump`` / ``result``) the op handlers call. Each
``pump`` advances the coroutine until it blocks waiting for a message it does not
yet have (or finishes), returning the messages it produced meanwhile. The host
shuttles those message batches to the other party and back until the enclave
session yields the verdict bit.

The 7 logical messages per comparison (deterministic order, by msg_id):
  1 sol2.enc_d.<sid>       KeyHolder -> Initiator   Enc(d_share)
  2 schemes_session_<sid+1> KeyHolder -> Initiator  public Paillier/DGK schemes
  3 step_1_session_<sid+1>  Initiator -> KeyHolder
  4 step_4b_session_<sid+1> KeyHolder -> Initiator
  5 step_4i_session_<sid+1> Initiator -> KeyHolder
  6 step_5_session_<sid+1>  KeyHolder -> Initiator
  7 sol2.enc_bit.<sid>      Initiator -> KeyHolder   Enc(verdict bit)

The relay is message-id agnostic: it shuttles whatever each side emits. The host
loop just alternates enclave <-> server until the enclave session is done.
"""
from __future__ import annotations

import asyncio
import base64
import json
import threading
from typing import Any, Awaitable, Callable

from tno.mpc.communication import Serialization

# A relayed message is the library's wire form (Serialization.pack output), so a
# RelaySession step batch is JSON/transport-ready and matches what the worker
# framing / VM2 HTTP body will carry.
Message = bytes


def encode_batch(batch: dict[str, Message]) -> bytes:
    """Serialize a message batch ({msg_id: packed_bytes}) to one transport blob.
    Used to put a RelaySession.pump() result into a worker response blob or a VM2
    HTTP body, and back, byte-for-byte."""
    return json.dumps(
        {k: base64.b64encode(v).decode("ascii") for k, v in batch.items()}
    ).encode("utf-8")


def decode_batch(blob: bytes) -> dict[str, Message]:
    """Inverse of ``encode_batch``; an empty blob decodes to an empty batch."""
    if not blob:
        return {}
    return {k: base64.b64decode(v) for k, v in json.loads(blob.decode("utf-8")).items()}


_SCHEMES_MSG_ID = "sol2.compare_schemes"


def serialize_public_schemes(scheme_paillier: Any, scheme_dgk: Any) -> bytes:
    """Wire form of the Initiator's public (Paillier, DGK) schemes, transferred
    enclave -> server ONCE at startup so the server can encrypt y = tau_q + r
    before the per-cycle relay even begins."""
    return Serialization.pack(
        (scheme_paillier, scheme_dgk), msg_id=_SCHEMES_MSG_ID, use_pickle=False)


def deserialize_public_schemes(blob: bytes) -> tuple[Any, Any]:
    """Inverse of ``serialize_public_schemes`` -> (scheme_paillier, scheme_dgk)."""
    return Serialization.unpack(blob)[1]


class _RelayCommunicator:
    """Communicator backed by in/out stores; the coroutine runs in a worker
    thread and blocks on ``recv`` until the driver ``deliver``s the message."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._inbox: dict[str, Message] = {}
        self._outbox: dict[str, Message] = {}
        self._waiting: str | None = None   # msg_id the coroutine is blocked on
        self._done = False
        self._error: BaseException | None = None

    # ---- called by the TNO coroutine (worker thread) ----
    async def send(self, party_id: str, message: Any, msg_id: str) -> None:
        packed = Serialization.pack(message, msg_id=msg_id, use_pickle=False)
        with self._cond:
            self._outbox[msg_id] = packed
            self._cond.notify_all()

    async def recv(self, party_id: str, msg_id: str) -> Any:
        with self._cond:
            while msg_id not in self._inbox:
                self._waiting = msg_id
                self._cond.notify_all()
                self._cond.wait()
            self._waiting = None
            packed = self._inbox.pop(msg_id)
        return Serialization.unpack(packed)[1]

    # ---- called by the op handler (driver thread) ----
    def deliver(self, messages: dict[str, Message]) -> None:
        with self._cond:
            self._inbox.update(messages)
            self._cond.notify_all()

    def pump(self) -> dict[str, Message]:
        """Block until the coroutine is waiting for a message it does not have
        yet (or has finished); return and clear the messages produced meanwhile."""
        with self._cond:
            while not (self._done or
                       (self._waiting is not None and self._waiting not in self._inbox)):
                self._cond.wait()
            if self._error is not None:
                raise self._error
            out = dict(self._outbox)
            self._outbox.clear()
            return out

    def mark_done(self, error: BaseException | None) -> None:
        with self._cond:
            self._done = True
            self._error = error
            self._cond.notify_all()

    @property
    def is_done(self) -> bool:
        with self._cond:
            return self._done


class RelaySession:
    """Drive one party's secure-comparison coroutine across discrete relay steps.

    ``coro_factory`` builds the awaitable given the relay communicator, e.g.
    ``lambda comm: secure_compare.keyholder_compare(comm, ...)``.
    """

    def __init__(self, coro_factory: Callable[[_RelayCommunicator], Awaitable[Any]]) -> None:
        self._comm = _RelayCommunicator()
        self._coro_factory = coro_factory
        self._thread: threading.Thread | None = None
        self._result: Any = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("session already started")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        error: BaseException | None = None
        try:
            self._result = asyncio.run(self._coro_factory(self._comm))
        except BaseException as exc:  # surfaced on the driver thread via pump/result
            error = exc
        finally:
            self._comm.mark_done(error)

    def deliver(self, messages: dict[str, Message]) -> None:
        self._comm.deliver(messages)

    def pump(self) -> dict[str, Message]:
        return self._comm.pump()

    @property
    def done(self) -> bool:
        return self._comm.is_done

    def result(self) -> Any:
        if self._thread is not None:
            self._thread.join()
        if self._comm._error is not None:
            raise self._comm._error
        return self._result


def drive_local(enclave: RelaySession, server: RelaySession, *, max_steps: int = 16) -> Any:
    """Reference in-process host relay: shuttle message batches between the two
    sessions until the enclave yields its result. Mirrors the deployment loop
    (``run_secure_compare``), which swaps these direct calls for RPC / HTTP.
    """
    enclave.start()
    server.start()
    e_out = enclave.pump()
    for _ in range(max_steps):
        server.deliver(e_out)
        s_out = server.pump()
        enclave.deliver(s_out)
        e_out = enclave.pump()
        if enclave.done:
            return enclave.result()
    raise RuntimeError("secure-comparison relay did not converge")


def run_secure_compare(ct_blinded: Any, nonce_hex: str | None, session_id: int,
                       *, enclave: Any, server: Any, max_steps: int = 16,
                       user_id: str = "") -> tuple[Any, Any]:
    """Host orchestration of one comparison over remote transports.

    ``enclave`` is the KeyHolder transport (enclave_client RPC in deployment):
        ``compare_init(ct_blinded, nonce_hex, session_id) -> (batch, done, verdict, signature)``
        ``compare_round(session_id, batch)               -> (batch, done, verdict, signature)``
    ``server`` is the Initiator transport (VM2 HTTP in deployment):
        ``compare_init(session_id, batch) -> (batch, done)``
        ``compare_round(session_id, batch) -> (batch, done)``

    The host shuttles the opaque message batches; it never inspects them. Returns
    ``(verdict_bit, signature)`` once the enclave session completes. The enclave
    decrypts the verdict and signs it; the server learns only its protocol view.
    """
    e_batch, e_done, verdict, signature = enclave.compare_init(
        ct_blinded, nonce_hex, session_id, user_id=user_id)
    s_batch, _ = server.compare_init(session_id, e_batch)
    for _ in range(max_steps):
        e_batch, e_done, verdict, signature = enclave.compare_round(session_id, s_batch)
        if e_done:
            return verdict, signature
        s_batch, _ = server.compare_round(session_id, e_batch)
    raise RuntimeError("secure-comparison relay did not converge")
