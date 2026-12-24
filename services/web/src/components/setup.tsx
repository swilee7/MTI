import { Camera, Minus, Plus } from "lucide-react";
import { useId } from "react";
import type { Exercise, Settings } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Pictogram } from "./pictogram";

function Stepper({ label, value, min, max, onChange }: { label: string; value: number; min: number; max: number; onChange: (v: number) => void }) {
  const id = useId();
  const set = (v: number) => onChange(Math.min(max, Math.max(min, Math.round(v) || min)));
  const btn = "grid size-11 place-items-center transition-colors hover:bg-muted disabled:opacity-40";
  return (
    <div>
      <label htmlFor={id} className="mb-1.5 block text-sm font-medium">{label}</label>
      <div className="flex items-center overflow-hidden rounded-md border border-input bg-card focus-within:outline-2 focus-within:outline-ring">
        <button type="button" className={btn} aria-label={`${label} : diminuer`} disabled={value <= min} onClick={() => set(value - 1)}><Minus aria-hidden className="size-4" /></button>
        <input
          id={id} type="number" inputMode="numeric" min={min} max={max} value={value}
          onChange={(e) => set(e.target.valueAsNumber)}
          className="h-11 w-full min-w-0 [appearance:textfield] bg-transparent text-center font-medium tabular-nums outline-none [&::-webkit-inner-spin-button]:appearance-none"
        />
        <button type="button" className={btn} aria-label={`${label} : augmenter`} disabled={value >= max} onClick={() => set(value + 1)}><Plus aria-hidden className="size-4" /></button>
      </div>
    </div>
  );
}

export function Toggle({ checked, onChange, disabled, children }: { checked: boolean; onChange: (v: boolean) => void; disabled?: boolean; children: string }) {
  return (
    <label className={cn("flex min-h-11 cursor-pointer items-center gap-3 text-sm", disabled && "cursor-not-allowed text-muted-foreground")}>
      <input type="checkbox" className="size-4 shrink-0 accent-[var(--success)]" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {children}
    </label>
  );
}

interface Props {
  exercises: Exercise[];
  value: Settings;
  onChange: (s: Settings) => void;
  /** Objectif de séries : inutile pour une vidéo importée. */
  target?: boolean;
}

export function Setup({ exercises, value, onChange, target = true }: Props) {
  const ex = exercises.find((e) => e.name === value.exercise) ?? exercises[0];
  const patch = (p: Partial<Settings>) => onChange({ ...value, ...p });
  const groups = [...new Set(exercises.map((e) => e.category))].sort((a, b) => a.localeCompare(b, "fr"));

  return (
    <div className="space-y-6">
      <fieldset>
        <legend className="sr-only">Exercice</legend>
        {groups.map((g) => (
          <div key={g} className="mb-3 last:mb-0">
            <p className="mb-1 px-3 text-xs font-medium text-muted-foreground">{g || "Autres"}</p>
            {exercises.filter((e) => e.category === g).map((e) => (
              <label
                key={e.name}
                className="flex min-h-14 cursor-pointer items-center gap-3 rounded-md px-3 transition-colors hover:bg-muted has-checked:bg-primary has-checked:text-primary-foreground has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ring"
              >
                <input type="radio" name="exercise" className="sr-only" checked={e.name === ex.name}
                  onChange={() => patch({ exercise: e.name, useMl: e.has_model })} />
                <Pictogram name={e.name} className="size-11 shrink-0" />
                <span className="font-medium">{e.display_name}</span>
              </label>
            ))}
          </div>
        ))}
      </fieldset>

      <div className="space-y-2 border-t pt-5 text-sm leading-relaxed">
        {ex.description && <p>{ex.description}</p>}
        {ex.camera_view && (
          <p className="flex gap-2 text-muted-foreground"><Camera aria-hidden className="mt-1 size-4 shrink-0" />Caméra {ex.camera_view}</p>
        )}
      </div>

      {target && (
        <div className="grid grid-cols-2 gap-3">
          <Stepper label="Séries" value={value.sets} min={1} max={10} onChange={(sets) => patch({ sets })} />
          <Stepper label="Répétitions" value={value.reps} min={1} max={50} onChange={(reps) => patch({ reps })} />
        </div>
      )}

      <details className="border-t pt-3">
        <summary className="min-h-11 content-center text-sm font-medium">Options d'analyse</summary>
        <Toggle checked={value.lite} onChange={(lite) => patch({ lite })}>Modèle rapide, un peu moins précis</Toggle>
        <Toggle checked={value.useMl && ex.has_model} disabled={!ex.has_model} onChange={(useMl) => patch({ useMl })}>
          {ex.has_model ? "Jugement par le modèle entraîné" : "Aucun modèle entraîné pour cet exercice"}
        </Toggle>
      </details>
    </div>
  );
}
