/**
 * Adapté de « Radial Progress », PrequelUI Animate — MIT — https://prequeluianimate.terravidhal.me
 * https://21st.dev/@infiniterraetincelle/components/radial-progress
 * Modifications : arc uni, une graduation par répétition, contenu central libre, sans compteur animé.
 */
import { motion, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface Props {
  value: number;
  max: number;
  /** Texte annoncé par les lecteurs d'écran. */
  label: string;
  size?: number;
  strokeWidth?: number;
  className?: string;
  children: ReactNode;
}

export function RadialProgress({ value, max, label, size = 232, strokeWidth = 14, className, children }: Props) {
  const reduce = useReducedMotion();
  const safeMax = Math.max(1, max);
  const ratio = Math.min(1, Math.max(0, value / safeMax));
  const margin = 12; // place des graduations
  const radius = (size - strokeWidth) / 2 - margin;
  const center = size / 2;
  const ticks = safeMax <= 50 ? safeMax : 50;

  return (
    <div
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={safeMax}
      aria-valuenow={Math.min(value, safeMax)}
      aria-valuetext={label}
      aria-label="Progression"
      className={cn("relative inline-grid place-items-center", className)}
      style={{ width: size, height: size }}
    >
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="-rotate-90" aria-hidden="true">
        <circle cx={center} cy={center} r={radius} fill="none" className="stroke-muted" strokeWidth={strokeWidth} />
        {ratio > 0 && (
          <motion.circle
            cx={center}
            cy={center}
            r={radius}
            fill="none"
            className="stroke-primary"
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            initial={{ pathLength: 0 }}
            animate={{ pathLength: ratio }}
            transition={reduce ? { duration: 0 } : { type: "spring", stiffness: 85, damping: 20, mass: 0.9 }}
          />
        )}
        {Array.from({ length: ticks }, (_, i) => (
          <line
            key={i}
            x1={center + radius + strokeWidth / 2 + 4}
            y1={center}
            x2={center + radius + strokeWidth / 2 + 10}
            y2={center}
            className={i / ticks < ratio ? "stroke-foreground" : "stroke-input"}
            strokeWidth={2}
            strokeLinecap="round"
            transform={`rotate(${((i + 1) / ticks) * 360} ${center} ${center})`}
          />
        ))}
      </svg>
      <div className="absolute inset-0 grid place-content-center text-center">{children}</div>
    </div>
  );
}
