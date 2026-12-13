"""Thread-safe WebSocket event hub bridging worker/download threads to connected clients."""

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any, Optional

from fastapi import WebSocket


@dataclass
class _Client:
    websocket: WebSocket
    owner: tuple
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=256))


class WebSocketManager:
    """Manages active WebSocket clients and delivers typed JSON events safely across threads."""

    def __init__(self):
        self._clients: list[_Client] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    async def connect(self, websocket: WebSocket, owner: tuple) -> _Client:
        await websocket.accept()
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        client = _Client(websocket=websocket, owner=owner)
        self._clients.append(client)
        return client

    def disconnect(self, client: _Client):
        if client in self._clients:
            self._clients.remove(client)

    async def send_loop(self, client: _Client):
        try:
            while True:
                event = await client.queue.get()
                await client.websocket.send_json(event)
        except Exception:
            pass

    async def broadcast(self, event_type: str, payload: Any, *, owner: Optional[tuple] = None):
        message = {
            "type": event_type,
            "timestamp": time.time(),
            "payload": payload,
        }
        for client in list(self._clients):
            if owner is not None and client.owner != owner and client.owner[:2] != ("ui", "local"):
                # Allow local single-user sessions or exact owner matches.
                if owner[:2] != ("internal", "startup"):
                    continue
            if client.queue.full():
                try:
                    client.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                client.queue.put_nowait(message)
            except asyncio.QueueFull:
                pass

    def broadcast_sync(self, event_type: str, payload: Any, *, owner: Optional[tuple] = None):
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
