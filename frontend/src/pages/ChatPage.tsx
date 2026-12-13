import React, { useEffect, useRef, useState } from "react";
import { Send, Square, Paperclip, Image as ImageIcon, Loader2, Bot, User, Power } from "lucide-react";
import { apiFetch, getApiBaseUrl, getSessionToken, mediaUrl, uploadMedia } from "@/api/client";
import type { AssistantItem, ChatModelItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface ChatMsg {
  role: "user" | "assistant";
  content: string;
}

export const ChatPage: React.FC = () => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  const [models, setModels] = useState<ChatModelItem[]>([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [assistants, setAssistants] = useState<AssistantItem[]>([]);
  const [selectedAssistant, setSelectedAssistant] = useState("__normal__");
  const [imageToolMode, setImageToolMode] = useState<"text" | "preview" | "run">("text");

  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState("");
  const [attachedImages, setAttachedImages] = useState<string[]>([]);
  const [attachedDocs, setAttachedDocs] = useState<string[]>([]);
  const [streaming, setStreaming] = useState(false);

  const threadEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    apiFetch<{ models: ChatModelItem[]; selected: string }>("/api/v1/chat/models")
      .then((res) => {
        setModels(res.models);
        if (res.selected) setSelectedModel(res.selected);
        else if (res.models[0]) setSelectedModel(res.models[0].name);
      })
      .catch(() => {});

    apiFetch<{ assistants: AssistantItem[] }>("/api/v1/chat/assistants")
      .then((res) => setAssistants(res.assistants))
      .catch(() => {});
  }, []);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSend = async () => {
    if (!input.trim() || streaming) return;
    const userMsg: ChatMsg = { role: "user", content: input.trim() };
    const nextHistory = [...messages, userMsg];
    setMessages([...nextHistory, { role: "assistant", content: "" }]);
    setInput("");
    setStreaming(true);

    const imgs = [...attachedImages];
    const docs = [...attachedDocs];
    setAttachedImages([]);
    setAttachedDocs([]);

    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      const token = getSessionToken();
      if (token) headers["X-RF-Token"] = token;

      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/completions`, {
        method: "POST",
        headers,
        credentials: "include",
        body: JSON.stringify({
          model: selectedModel || undefined,
          messages: nextHistory,
          assistant: selectedAssistant,
          image_tool_mode: imageToolMode,
          images: imgs,
          attachments: docs,
          stream: true,
        }),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`Chat failed (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let accumulated = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const dataStr = trimmed.slice(5).trim();
          if (dataStr === "[DONE]") continue;
          try {
            const parsed = JSON.parse(dataStr);
            if (parsed.error) {
              throw new Error(parsed.error);
            }
            const delta = parsed?.choices?.[0]?.delta?.content;
            if (typeof delta === "string") {
              accumulated += delta;
              setMessages((prev) => {
                const copy = [...prev];
                copy[copy.length - 1] = { role: "assistant", content: accumulated };
                return copy;
              });
            }
            const finalContent = parsed?.result?.choices?.[0]?.message?.content;
            if (parsed.done && typeof finalContent === "string") {
              accumulated = finalContent;
              setMessages((prev) => {
                const copy = [...prev];
                copy[copy.length - 1] = { role: "assistant", content: accumulated };
                return copy;
              });
            }
          } catch (e) {
            if (e instanceof Error && e.message !== "Unexpected end of JSON input") {
              // ignore partial chunks
            }
          }
        }
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Chat request failed.");
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      {/* Top Bar */}
      <div className="rf-elevated border-b px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="rf-input px-2.5 py-1.5 text-xs max-w-xs"
          >
            {models.length === 0 && <option value="">{t("No local GGUF chat models")}</option>}
            {models.map((m) => (
              <option key={m.name} value={m.name}>
                {m.name}
              </option>
            ))}
          </select>
          <select
            value={selectedAssistant}
            onChange={(e) => setSelectedAssistant(e.target.value)}
            className="rf-input px-2.5 py-1.5 text-xs"
          >
            {assistants.map((a) => (
              <option key={a.identity} value={a.identity}>
                {a.name}
              </option>
            ))}
          </select>
          <div className="flex items-center gap-1 bg-[var(--rf-bg-input)] p-0.5 rounded-lg border border-[var(--rf-border)] text-xs">
            {(["text", "preview", "run"] as const).map((mode) => (
              <button
                key={mode}
                onClick={() => setImageToolMode(mode)}
                className={`px-2 py-1 rounded capitalize cursor-pointer ${
                  imageToolMode === mode
                    ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-medium"
                    : "text-[var(--rf-text-muted)]"
                }`}
              >
                {t(mode === "text" ? "Text" : mode === "preview" ? "Preview" : "Run")}
              </button>
            ))}
          </div>
        </div>

        <button
          onClick={() => apiFetch("/api/v1/chat/unload", { method: "POST" })}
          className="rf-btn-secondary px-2.5 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
        >
          <Power className="w-3.5 h-3.5" />
          <span>{t("Unload")}</span>
        </button>
      </div>

      {/* Thread */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-sm text-[var(--rf-text-dim)] gap-2">
            <Bot className="w-10 h-10 opacity-30" />
            <div>{t("Chat locally with your installed GGUF models.")}</div>
          </div>
        )}
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`flex gap-3 max-w-3xl ${m.role === "user" ? "ml-auto flex-row-reverse" : ""}`}
          >
            <div className="w-8 h-8 rounded-lg rf-panel flex items-center justify-center shrink-0">
              {m.role === "user" ? <User className="w-4 h-4" /> : <Bot className="w-4 h-4 text-[var(--rf-accent)]" />}
            </div>
            <div
              className={`rounded-xl px-4 py-2.5 text-sm whitespace-pre-wrap break-words ${
                m.role === "user"
                  ? "bg-[var(--rf-accent-soft)] border border-[var(--rf-accent)]/30"
                  : "rf-panel"
              }`}
            >
              {m.content || (streaming && idx === messages.length - 1 ? <Loader2 className="w-4 h-4 animate-spin" /> : "")}
            </div>
          </div>
        ))}
        <div ref={threadEndRef} />
      </div>

      {/* Composer */}
      <div className="rf-elevated border-t p-3 space-y-2 shrink-0">
        {(attachedImages.length > 0 || attachedDocs.length > 0) && (
          <div className="flex flex-wrap gap-2 text-xs">
            {attachedImages.map((p) => (
              <span key={p} className="rf-panel px-2 py-1 rounded flex items-center gap-1.5">
                <img src={mediaUrl(p)} alt="" className="w-5 h-5 object-cover rounded" />
                <span className="truncate max-w-32">{p.split(/[\\/]/).pop()}</span>
              </span>
            ))}
            {attachedDocs.map((p) => (
              <span key={p} className="rf-panel px-2 py-1 rounded">
                {p.split(/[\\/]/).pop()}
              </span>
            ))}
          </div>
        )}
        <div className="flex items-end gap-2">
          <label className="rf-btn-secondary p-2.5 cursor-pointer" title={t("Attach image")}>
            <ImageIcon className="w-4 h-4" />
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={async (e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                const up = await uploadMedia(file);
                setAttachedImages((prev) => [...prev, up.path]);
              }}
            />
          </label>
          <label className="rf-btn-secondary p-2.5 cursor-pointer" title={t("Attach document")}>
            <Paperclip className="w-4 h-4" />
            <input
              type="file"
              accept=".txt,.md,.pdf,.csv,.json"
              className="hidden"
              onChange={async (e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                const up = await uploadMedia(file);
                setAttachedDocs((prev) => [...prev, up.path]);
              }}
            />
          </label>
          <textarea
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            placeholder={t("Message local Chat...")}
            className="rf-input flex-1 px-3 py-2 text-sm resize-none"
          />
          {streaming ? (
            <button
              onClick={() => apiFetch("/api/v1/chat/stop", { method: "POST" })}
              className="bg-[var(--rf-danger)] text-white p-2.5 rounded-lg cursor-pointer"
            >
              <Square className="w-4 h-4 fill-current" />
            </button>
          ) : (
            <button
              onClick={handleSend}
              disabled={!input.trim()}
              className="rf-btn-primary p-2.5 cursor-pointer"
            >
              <Send className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
