export function JobProgressBar({ progress, label }: { progress: number | null; label: string }) {
  const percent = progress === null ? undefined : Math.round(progress * 100);
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuenow={percent}
      className="w-full h-2 rounded-full bg-[var(--rf-bg-input)] overflow-hidden"
    >
      <div
        className={`h-full bg-[var(--rf-accent)] ${
          percent === undefined
            ? "w-full opacity-40 motion-safe:animate-pulse"
            : "transition-all duration-200"
        }`}
        style={percent === undefined ? undefined : { width: `${percent}%` }}
      />
    </div>
  );
}
