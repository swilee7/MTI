import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

const variants = {
  primary: "bg-primary text-primary-foreground hover:bg-primary/85",
  secondary: "bg-secondary text-secondary-foreground hover:bg-secondary/85",
  outline: "border border-input bg-card hover:bg-muted",
  ghost: "hover:bg-muted",
};
export const buttonClass = (variant: keyof typeof variants = "primary", className?: string) =>
  cn(
    "inline-flex min-h-11 items-center justify-center gap-2 rounded-md px-4 text-sm font-medium transition-colors duration-150 disabled:opacity-50",
    variants[variant],
    className,
  );

export function Button({ variant, className, ...props }: ComponentProps<"button"> & { variant?: keyof typeof variants }) {
  return <button type="button" className={buttonClass(variant, className)} {...props} />;
}
