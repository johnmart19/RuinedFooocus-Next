import { getApiBaseUrl, getSessionToken } from "./client";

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
    if (
      this.ws &&
      (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    const base = getApiBaseUrl().replace(/^http/, "ws");
    const token = getSessionToken();
    const url = token
      ? `${base}/api/v1/ws?token=${encodeURIComponent(token)}`
      : `${base}/api/v1/ws`;
    const socket = new WebSocket(url);
    this.ws = socket;

    socket.onopen = () => {
      if (this.pingTimer !== null) window.clearInterval(this.pingTimer);
      this.pingTimer = window.setInterval(() => {
        if (socket.readyState === WebSocket.OPEN) {
          socket.send("ping");
        }
      }, 20000);
    };

    socket.onmessage = (evt) => {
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
