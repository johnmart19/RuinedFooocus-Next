import { useCallback, useEffect, useEffectEvent, useState } from "react";

import { apiFetch } from "@/api/client";

/** Editor rows that run Sculta's mesh tools ("sculta:decimate", ...). */
export const SCULTA_PREFIX = "sculta:";

export const isScultaTemplate = (template: string) => template.startsWith(SCULTA_PREFIX);

export interface ScultaState {
  runtime: { tag: string; asset: string; directory: string } | null;
  /** The newest release (checked every few hours online), or null. */
  latest?: string | null;
  install: { phase: string; message: string; done: number; total: number; error: string | null };
  available: boolean;
  repository: string;
  license: string;
}

const BUSY = new Set(["checking", "downloading", "unpacking"]);

export const scultaInstalling = (state: ScultaState | null) =>
  Boolean(state && BUSY.has(state.install.phase));

/** Sculta's runtime and install progress; polls while an install runs. */
export function useScultaRuntime(onInstalled?: () => void) {
  const [state, setState] = useState<ScultaState | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setState(await apiFetch<ScultaState>("/api/v1/sculta"));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const installed = useEffectEvent(() => onInstalled?.());

  useEffect(() => {
    let cancelled = false;
    apiFetch<ScultaState>("/api/v1/sculta")
      .then((next) => {
        if (!cancelled) setState(next);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const installing = scultaInstalling(state);
  useEffect(() => {
    if (!installing) return;
    const timer = window.setInterval(async () => {
      try {
        const next = await apiFetch<ScultaState>("/api/v1/sculta");
        setState(next);
        if (next.install.phase === "ready") installed();
      } catch {
        /* the next tick retries */
      }
    }, 700);
    return () => window.clearInterval(timer);
  }, [installing]);

  const install = useCallback(async () => {
    setError(null);
    try {
      const install = await apiFetch<ScultaState["install"]>("/api/v1/sculta/runtime/install", {
        method: "POST",
      });
      setState((cur) => (cur ? { ...cur, install } : cur));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
    void refresh();
  }, [refresh]);

  return { state, error, installing, install, refresh };
}

export interface ScultaRunResult {
  run_id: string;
  status: string;
  text: string;
  report: Record<string, unknown> | null;
  images: { path: string; filename: string; url: string; kind: string }[];
}

export function runSculta(
  action: string,
  source: string,
  options: Record<string, unknown>,
  runId: string,
): Promise<ScultaRunResult> {
  return apiFetch<ScultaRunResult>("/api/v1/sculta/run", {
    method: "POST",
    body: JSON.stringify({ action, source, options, run_id: runId }),
  });
}

export function cancelSculta(runId: string): Promise<unknown> {
  return apiFetch(`/api/v1/sculta/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
}
