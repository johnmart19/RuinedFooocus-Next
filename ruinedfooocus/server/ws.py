"""Thread-safe WebSocket event hub bridging worker/download threads to connected clients."""

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket

MAX_PENDING = 256


def _progress_key(message):
    """Progress of one job or download: only its newest update needs sending."""
    if not message["type"].endswith(".progress"):
        return None
    payload = message["payload"] if isinstance(message["payload"], dict) else {}
    return message["type"], payload.get("job_id", payload.get("download_id", payload.get("id")))


def _droppable(message):
    """What a page that fell far behind can miss: progress, and sound played meanwhile (about
    100 KB a piece), since the finished file has all of it."""
    return message["type"] == "job.audio" or _progress_key(message) is not None


@dataclass
class _Client:
    websocket: WebSocket
    owner: tuple
    # A guest sees only events about its own jobs, not the owner's downloads or models.
    guest: bool = False
    pending: deque = field(default_factory=deque)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    connected_at: float = field(default_factory=time.time)

    def push(self, message):
        """Queue a message. Progress replaces the same job's older progress; when the
        queue is full, the oldest progress or piece of sound goes first and other events are
        never dropped."""
        key = _progress_key(message)
        if key is not None:
            for index, queued in enumerate(self.pending):
                if _progress_key(queued) == key:
                    self.pending[index] = message
                    self.ready.set()
                    return
        if len(self.pending) >= MAX_PENDING:
            oldest = next((i for i, queued in enumerate(self.pending) if _droppable(queued)), None)
            if oldest is not None:
                del self.pending[oldest]
            elif _droppable(message):
                return  # Full of events that must arrive; this one can be missed.
        self.pending.append(message)
        self.ready.set()

    async def pop(self):
        while not self.pending:
            self.ready.clear()
            await self.ready.wait()
        return self.pending.popleft()


async def _close(websocket: WebSocket, code=4401):
    try:
        await websocket.close(code=code)
    except Exception:  # already gone
        pass


class WebSocketManager:
    """Manages active WebSocket clients and delivers typed JSON events safely across threads."""

    def __init__(self):
        self._clients: list[_Client] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    async def connect(self, websocket: WebSocket, owner: tuple, *, guest: bool = False) -> _Client:
        await websocket.accept()
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        client = _Client(websocket=websocket, owner=owner, guest=guest)
        self._clients.append(client)
        return client

    def client_count(self) -> int:
        return len(self._clients)

    def live(self) -> list[dict]:
        """Who is connected right now: one row per open WebSocket."""
        rows = []
        for client in list(self._clients):
            ws = client.websocket
            rows.append(
                {
                    "owner": client.owner,
                    "ip": ws.client.host if ws.client else "",
                    "agent": ws.headers.get("user-agent", "")[:160],
                    "since": client.connected_at,
                }
            )
        return rows

    def close_where(self, match) -> int:
        """Close the live connections for which match(owner, ip) is true (a sign-out or block)."""
        gone = [
            c
            for c in list(self._clients)
            if match(c.owner, c.websocket.client.host if c.websocket.client else "")
        ]
        for client in gone:
            self.disconnect(client)
            if self._loop is not None and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(_close(client.websocket), self._loop)
        return len(gone)

    def disconnect(self, client: _Client):
        if client in self._clients:
            self._clients.remove(client)

    async def send_loop(self, client: _Client):
        try:
            while True:
                event = await client.pop()
                await client.websocket.send_json(event)
        except Exception as error:
            # Nobody sends to this page any more: without this its messages would pile up.
            # It connects again by itself and asks for what it missed.
            logging.debug("A page's connection ended: %s", error)
            self.disconnect(client)
            await _close(client.websocket, 1011)

    async def broadcast(self, event_type: str, payload: Any, *, owner: tuple | None = None):
        message = {
            "type": event_type,
            "timestamp": time.time(),
            "payload": payload,
        }
        for client in list(self._clients):
            if owner is None and client.guest:
                continue
            if (
                owner is not None
                and client.owner != owner
                and (client.guest or client.owner[0] not in ("ui", "ui-login"))
            ):
                # The owner's pages and the desktop app see every job; a guest only its own.
                if owner[:2] != ("internal", "startup"):
                    continue
            client.push(message)

    def broadcast_sync(self, event_type: str, payload: Any, *, owner: tuple | None = None):
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            loop.create_task(self.broadcast(event_type, payload, owner=owner))
        else:
            loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self.broadcast(event_type, payload, owner=owner))
            )


ws_manager = WebSocketManager()
