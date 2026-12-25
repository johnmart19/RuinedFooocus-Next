import { getApiBaseUrl, getSessionToken, hasBackend } from "./client";

type WsEventHandler = (event: {
  type: string;
  timestamp: number;
  payload: Record<string, unknown>;
}) => void;

class BackendWebSocket {
  private ws: WebSocket | null = null;
  private listeners = new Set<WsEventHandler>();
  private reconnectTimer: number | null = null;
  private pingTimer: number | null = null;
  private stopped = false;
  private url = "";

  get connected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  subscribe(handler: WsEventHandler): () => void {
    this.listeners.add(handler);
    return () => this.listeners.delete(handler);
  }

  connect() {
    this.stopped = false;
    this.openSocket();
  }

  disconnect() {
    this.stopped = true;
    if (this.reconnectTimer !== null) window.clearTimeout(this.reconnectTimer);
    if (this.pingTimer !== null) window.clearInterval(this.pingTimer);
    this.ws?.close();
    this.ws = null;
  }

  private openSocket() {
    if (this.stopped) return;
    if (this.reconnectTimer !== null) window.clearTimeout(this.reconnectTimer);
    this.reconnectTimer = null;
    // The desktop backend stopped or restarts: connect() comes with its next address.
    if (!hasBackend()) return;
    const base = getApiBaseUrl().replace(/^http/, "ws");
    const token = getSessionToken();
    const url = token
      ? `${base}/api/v1/ws?token=${encodeURIComponent(token)}`
      : `${base}/api/v1/ws`;
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) {
      if (this.url === url) return;
      this.ws.close(); // Another backend, or another login: its events are not ours.
    }
    const socket = new WebSocket(url);
    this.ws = socket;
    this.url = url;

    socket.onopen = () => {
      if (this.pingTimer !== null) window.clearInterval(this.pingTimer);
      this.pingTimer = window.setInterval(() => {
        if (socket.readyState === WebSocket.OPEN) {
          socket.send("ping");
        }
      }, 20000);
    };

    socket.onmessage = (evt) => {
      if (this.ws !== socket) return;
      try {
        const parsed = JSON.parse(evt.data);
        for (const listener of this.listeners) {
          listener(parsed);
        }
      } catch {
        // ignore malformed frames
      }
    };

    socket.onclose = () => {
      if (this.ws !== socket) return; // Replaced: the new one has its own timers.
      if (this.pingTimer !== null) {
        window.clearInterval(this.pingTimer);
        this.pingTimer = null;
      }
      this.ws = null;
      if (!this.stopped) {
        this.reconnectTimer = window.setTimeout(() => this.openSocket(), 2000);
      }
    };
  }
}

export const backendWs = new BackendWebSocket();
