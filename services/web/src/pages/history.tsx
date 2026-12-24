import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, ChevronRight } from "lucide-react";
import { Link, useParams } from "react-router";
import { Pictogram } from "@/components/pictogram";
import { Report } from "@/components/report";
import { buttonClass } from "@/components/ui/button";
import { Notice } from "@/components/ui/notice";
import { api } from "@/lib/api";
import { fmtDate } from "@/lib/utils";

const useExercises = () => useQuery({ queryKey: ["exercises"], queryFn: api.exercises }).data;

export function HistoryPage() {
  const exercises = useExercises();
  const { data, error } = useQuery({ queryKey: ["sessions"], queryFn: api.sessions });
  const done = data?.filter((s) => s.summary);
  return (
    <div className="max-w-3xl">
      <h1 className="text-4xl">Historique</h1>
      <div className="mt-6">
        {error && <Notice tone="error">{error.message}</Notice>}
        {!data && !error && <p role="status" className="text-sm text-muted-foreground">Chargement des séances…</p>}
        {done?.length === 0 && (
          <div className="space-y-4">
            <p className="text-muted-foreground">Vos bilans apparaîtront ici après votre première séance.</p>
            <Link to="/" className={buttonClass("primary")}>Démarrer une séance</Link>
          </div>
        )}
        <ul className="divide-y">
          {done?.map((s) => (
            <li key={s.id}>
              <Link to={`/historique/${s.id}`} className="-mx-3 flex items-center gap-4 rounded-md px-3 py-3 transition-colors hover:bg-muted">
                <Pictogram name={s.exercise} className="size-11 shrink-0" />
                <span className="min-w-0 flex-1">
                  <span className="block font-medium">{exercises?.find((e) => e.name === s.exercise)?.display_name ?? s.exercise}</span>
                  <span className="block truncate text-sm text-muted-foreground">{fmtDate(s.created)}, {s.kind === "live" ? "caméra" : s.filename ?? "vidéo"}</span>
                </span>
                <span className="hidden text-sm tabular-nums text-muted-foreground sm:block">{s.summary!.good_reps} / {s.summary!.total_reps} correctes</span>
                <span className="w-14 text-right font-display text-3xl font-semibold tabular-nums" aria-label={`Score ${s.summary!.score} sur 100`}>{s.summary!.score}</span>
                <ChevronRight aria-hidden className="size-4 text-muted-foreground" />
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

export function SessionPage() {
  const { id = "" } = useParams();
  const exercises = useExercises();
  const { data, error } = useQuery({ queryKey: ["session", id], queryFn: () => api.session(id) });
  const exercise = exercises?.find((e) => e.name === data?.exercise);
  return (
    <div className="max-w-5xl">
      <Link to="/historique" className="-ml-2 inline-flex min-h-11 items-center gap-2 rounded-md px-2 text-sm text-muted-foreground hover:text-foreground"><ArrowLeft aria-hidden className="size-4" />Historique</Link>
      {error && <Notice tone="error">{error.message}</Notice>}
      {data && (
        <>
          <h1 className="mt-2 text-4xl">{exercise?.display_name ?? data.exercise}</h1>
          <p className="mt-1 mb-8 text-sm text-muted-foreground">{fmtDate(data.created)}</p>
          {data.files.includes("annotated.mp4") && <video controls playsInline src={api.fileUrl(data.id, "annotated.mp4")} className="mb-8 max-h-[70dvh] w-full rounded-lg bg-[#0f172a]" />}
          <Report session={data} exercise={exercise} />
        </>
      )}
    </div>
  );
}
