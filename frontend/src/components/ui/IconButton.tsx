import type { ButtonHTMLAttributes, ComponentType } from "react";

/** A button with only an icon: 32 px, always named for the tooltip and screen readers. */
export function IconButton({
  icon: Icon,
  label,
  variant = "ghost",
  className = "",
  ...rest
}: {
  icon: ComponentType<{ className?: string }>;
  label: string;
  variant?: "ghost" | "secondary" | "danger";
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "title">) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={`rf-btn-${variant} grid h-8 w-8 shrink-0 cursor-pointer place-items-center ${className}`}
      {...rest}
    >
      <Icon className="h-4 w-4" />
    </button>
  );
}
