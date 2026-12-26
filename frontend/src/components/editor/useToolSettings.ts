import { useCallback, useState } from "react";

/** A tool's settings as one object, and the way to change some of them. */
export function useToolSettings<T extends object>(start: T) {
  const [settings, setSettings] = useState<T>(start);
  const change = useCallback(
    (patch: Partial<T> | ((now: T) => Partial<T>)) =>
      setSettings((now) => ({ ...now, ...(typeof patch === "function" ? patch(now) : patch) })),
    [],
  );
  return [settings, change] as const;
}
