import { Check, CircleAlert, Play, Square, Volume2, VolumeX } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { Pictogram } from "@/components/pictogram";
import { Setup } from "@/components/setup";
import { Button, buttonClass } from "@/components/ui/button";
import { Notice } from "@/components/ui/notice";
import { RadialProgress } from "@/components/ui/radial-progress";
import type { Exercise, Frame, Summary } from "@/lib/api";
import { useLive } from "@/lib/useLive";
import { useSettings } from "@/lib/useSettings";
import { cn, fmt, plural } from "@/lib/utils";

/** Un seul message à la fois, le plus urgent d'abord. */
function feedback(f: Frame | null): { text: string; tone: "bad" | "good" | "info" } | null {
  if (!f) return null;
  if (!f.started) return { text: f.framing[0] ?? "Cadrage correct, ne bougez plus", tone: "info" };
  if (!f.person) return { text: "Personne dans l'image", tone: "info" };
  if (f.messages[0]) return { text: f.messages[0], tone: "bad" };
  if (f.notice) return { text: f.notice.text, tone: f.notice.good ? "good" : "bad" };
  if (f.objective_reached) return { text: "Objectif atteint", tone: "good" };
  return null;
}

function Counter({ frame, exercise }: { frame: Frame; exercise: Exercise }) {
  const wrong = frame.total_reps - frame.good_reps;
  return (
    <div className="flex flex-col items-center">
      <RadialProgress value={frame.rep_in_set} max={frame.target_reps} label={`${frame.rep_in_set} répétitions sur ${frame.target_reps}, série ${frame.set} sur ${frame.target_sets}`}>
        <span className="font-display text-8xl leading-none font-semibold tabular-nums">{frame.rep_in_set}</span>
        <span className="text-sm text-muted-foreground">sur {frame.target_reps}</span>
      </RadialProgress>
      <p className="mt-2 font-display text-2xl font-medium">Série {frame.set} sur {frame.target_sets}</p>
      <dl className="mt-6 w-full divide-y text-sm [&>div]:flex [&>div]:justify-between [&>div]:py-2.5 [&_dd]:font-medium [&_dd]:tabular-nums [&_dt]:text-muted-foreground">
        <div><dt>Correctes</dt><dd>{frame.good_reps}</dd></div>
        <div><dt>À corriger</dt><dd className={cn(wrong > 0 && "text-destructive-text")}>{wrong}</dd></div>
        <div><dt>Phase</dt><dd>{frame.started ? exercise.phase_labels[frame.state] : "Cadrage"}</dd></div>
        <div><dt>Angle</dt><dd>{frame.angle == null ? "–" : `${fmt(frame.angle)}°`} <span className="font-normal text-muted-foreground">(visé {fmt(exercise.thresholds.down)}°)</span></dd></div>
      </dl>
    </div>
  );
}

function Done({ id, summary, onRestart }: { id: string; summary: Summary; onRestart: () => void }) {
  return (
    <div>
      <h2 className="text-2xl">Séance terminée</h2>
      <p className="mt-3 font-display text-7xl leading-none font-semibold tabular-nums">{summary.score}<span className="text-2xl font-medium text-muted-foreground"> / 100</span></p>
      <p className="mt-3 text-sm leading-relaxed">
        {plural(summary.good_reps, "correcte")} sur {summary.total_reps}.
        {summary.frequent_errors[0] && ` Erreur la plus fréquente : ${summary.frequent_errors[0][0].toLowerCase()}.`}
      </p>
      <div className="mt-6 grid gap-2">
        <Link to={`/historique/${id}`} className={buttonClass("primary")}>Voir le bilan</Link>
        <Button variant="outline" onClick={onRestart}>Nouvelle séance</Button>
      </div>
    </div>
  );
}

export function LivePage() {
  const { exercises, exercise, settings, setSettings, error: loadError, refetch } = useSettings();
  const [voice, setVoice] = useState(true);
  const [reviewing, setReviewing] = useState(true);
  const live = useLive(voice);
  const active = live.status !== "idle" && live.status !== "done";
  const message = active ? feedback(live.frame) : null;

  if (loadError) return <Notice tone="error" action={<Button variant="outline" onClick={() => refetch()}>Réessayer</Button>}>{loadError.message}</Notice>;
  if (!exercises || !exercise) return <p role="status" className="text-sm text-muted-foreground">Chargement des exercices…</p>;

  const begin = () => {
    setReviewing(true);
    void live.start(settings);
  };

  return (
    <div className="grid gap-6 md:grid-cols-[minmax(0,1fr)_18rem] lg:grid-cols-[minmax(0,1fr)_21rem] lg:gap-10">
      <section aria-label="Caméra" className="md:sticky md:top-6 md:self-start">
        <h1 className="sr-only">Séance en direct</h1>
        <div className="relative overflow-hidden rounded-lg bg-[#0f172a] text-white">
          <canvas ref={live.canvasRef} role="img" aria-label="Image de la caméra avec le squelette détecté" className={cn("block max-h-[calc(100dvh-10rem)] w-full object-contain md:aspect-4/3", active ? "aspect-4/3" : "aspect-3/2", !live.hasImage && "invisible")} />
          {!live.hasImage && (
            <div className="absolute inset-0 grid place-content-center justify-items-center gap-2 p-4 text-center lg:gap-4">
              <Pictogram name={exercise.name} className="size-20 text-primary sm:size-40 lg:size-56" />
              <p className="font-display text-2xl font-semibold sm:text-4xl">{exercise.display_name}</p>
              <p className="max-w-sm text-sm text-white/75">
                {active ? "Ouverture de la caméra…" : "Placez-vous pour que tout le corps soit visible. Le comptage démarre dès que le cadrage est bon."}
              </p>
            </div>
          )}
          <div role="status" aria-atomic="true" className="absolute inset-x-0 bottom-0">
            {message && (
              <p className={cn(
                "flex items-center gap-3 px-5 py-4 font-display text-2xl font-semibold sm:text-4xl",
                message.tone === "bad" && "bg-[#b91c1c] text-white",
                message.tone === "good" && "bg-primary text-black",
                message.tone === "info" && "bg-[#0f172a] text-white",
              )}>
                {message.tone === "bad" && <CircleAlert aria-hidden className="size-7 shrink-0" />}
                {message.tone === "good" && <Check aria-hidden className="size-7 shrink-0" />}
                {message.text}
              </p>
            )}
          </div>
        </div>
        {live.error && <div className="mt-4"><Notice tone="error">{live.error}</Notice></div>}
      </section>

      <aside aria-label={active ? "Progression" : "Réglages"}>
        {active ? (
          <div className="space-y-6">
            {live.frame ? <Counter frame={live.frame} exercise={exercise} /> : <p className="text-sm text-muted-foreground">Connexion au service d'analyse…</p>}
            <div className="grid gap-2">
              <Button variant="secondary" disabled={live.status !== "running"} onClick={live.stop}>
                <Square aria-hidden className="size-4" />{live.status === "stopping" ? "Calcul du bilan…" : "Terminer la séance"}
              </Button>
              {live.frame && !live.frame.started && <Button variant="outline" onClick={live.skipFraming}>Commencer sans attendre le cadrage</Button>}
              <Button variant="ghost" aria-pressed={voice} onClick={() => setVoice(!voice)}>
                {voice ? <Volume2 aria-hidden className="size-4" /> : <VolumeX aria-hidden className="size-4" />}
                {voice ? "Couper la voix" : "Activer la voix"}
              </Button>
            </div>
          </div>
        ) : live.result && reviewing ? (
          <Done id={live.result.id} summary={live.result.summary} onRestart={() => setReviewing(false)} />
        ) : (
          <div className="space-y-6">
            <Setup exercises={exercises} value={settings} onChange={setSettings} />
            <Button className="min-h-13 w-full text-base" onClick={begin}><Play aria-hidden className="size-4 fill-current" />Démarrer la séance</Button>
          </div>
        )}
      </aside>
    </div>
  );
}
