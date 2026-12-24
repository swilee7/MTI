import { CircleAlert, Info } from "lucide-react";
import type { ReactNode } from "react";

export function Notice({ tone = "info", children, action }: { tone?: "info" | "error"; children: ReactNode; action?: ReactNode }) {
  const Icon = tone === "error" ? CircleAlert : Info;
  return (
    <div role={tone === "error" ? "alert" : "status"} className="flex items-start gap-3 rounded-md border bg-card p-4 text-sm">
      <Icon aria-hidden className={`mt-0.5 size-4 shrink-0 ${tone === "error" ? "text-destructive-text" : "text-muted-foreground"}`} />
      <div className="flex-1 leading-relaxed">{children}</div>
      {action}
    </div>
  );
}
