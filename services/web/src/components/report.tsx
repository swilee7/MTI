import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type Exercise, type Rep, type Session } from "@/lib/api";
import { fmt, pct, plural } from "@/lib/utils";
import { buttonClass } from "./ui/button";
import { Notice } from "./ui/notice";

const FILES: [string, string][] = [
  ["annotated.mp4", "Vidéo annotée"],
  ["report.md", "Rapport"],
  ["reps.csv", "Répétitions (CSV)"],
  ["frames.csv", "Angles (CSV)"],
];

const kind = (r: Rep) => (r.status === "correcte" ? "good" : r.status === "incorrecte" ? "bad" : "partial");
const KIND = {
  good: { text: "Correcte", color: "var(--success)", className: "text-success" },
  bad: { text: "Incorrecte", color: "var(--destructive)", className: "text-destructive-text" },
  partial: { text: "Incomplète", color: "var(--warning)", className: "text-warning" },
};

function verdict(good: number, total: number, partial: number) {
  if (!total) return partial ? "Aucune répétition complète : augmentez l'amplitude." : "Aucune répétition détectée.";
  if (good === total && !partial) return "Toutes les répétitions sont correctes.";
  return `${good} répétition${good > 1 ? "s" : ""} correcte${good > 1 ? "s" : ""} sur ${total + partial}.`;
}

export function Report({ session, exercise }: { session: Session; exercise?: Exercise }) {
  const s = session.summary;
  const { data, error } = useQuery({ queryKey: ["detail", session.id], queryFn: () => api.detail(session.id), enabled: !!s });
  if (!s) return <Notice>Cette séance n'a pas de bilan.</Notice>;

  const counts = new Map<string, number>([...s.frequent_errors, ...s.warnings]);
  const errors = [...counts].sort((a, b) => b[1] - a[1]);
  const worst = Math.max(1, ...errors.map(([, n]) => n));
  const files = FILES.filter(([name]) => session.files.includes(name));

  return (
    <div className="space-y-10">
      <section className="flex flex-wrap items-end gap-x-10 gap-y-4">
        <p className="font-display text-8xl leading-[0.8] font-semibold tabular-nums">
          {s.score}<span className="text-3xl font-medium text-muted-foreground"> / 100</span>
        </p>
        <div>
          <p className="text-lg font-medium">{verdict(s.good_reps, s.total_reps, s.partial_reps)}</p>
          <p className="mt-1 text-sm text-muted-foreground">
            {pct(s.good_rate)} de bonne exécution, {fmt(s.duration_s)} s
            {s.mean_rep_duration_s != null && `, ${fmt(s.mean_rep_duration_s, 1)} s par répétition`}
            {s.partial_reps > 0 && `, ${plural(s.partial_reps, "tentative incomplète", "tentatives incomplètes")}`}
          </p>
        </div>
      </section>

      {errors.length > 0 && (
        <section>
          <h2 className="text-2xl">À corriger</h2>
          <ul className="mt-4 max-w-2xl space-y-4">
            {errors.map(([label, n]) => {
              const advice = exercise?.checks.find((c) => c.label === label)?.message;
              return (
                <li key={label}>
                  <div className="flex items-baseline justify-between gap-4 text-sm">
                    <span className="font-medium">{label}</span>
                    <span className="tabular-nums text-muted-foreground">{n} fois</span>
                  </div>
                  <div className="mt-1.5 h-1.5 rounded-full bg-muted"><div className="h-full rounded-full bg-destructive" style={{ width: `${(n / worst) * 100}%` }} /></div>
                  {advice && <p className="mt-1.5 text-sm text-muted-foreground">{advice}</p>}
                </li>
              );
            })}
          </ul>
        </section>
      )}

      {error && <Notice tone="error">{error.message}</Notice>}
      {data && data.curve.length > 1 && (
        <section>
          <h2 className="text-2xl">Amplitude du mouvement</h2>
          <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted-foreground">
            {(Object.keys(KIND) as (keyof typeof KIND)[]).filter((k) => data.reps.some((r) => kind(r) === k)).map((k) => (
              <li key={k} className="flex items-center gap-2"><span aria-hidden className="size-3 rounded-sm opacity-50" style={{ background: KIND[k].color }} />{KIND[k].text}</li>
            ))}
          </ul>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer>
              <LineChart data={data.curve} margin={{ top: 8, right: 8, bottom: 4, left: -12 }}>
                <CartesianGrid vertical={false} stroke="var(--border)" />
                <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={(v) => `${fmt(v)} s`} stroke="var(--muted-foreground)" fontSize={12} tickLine={false} />
                <YAxis unit="°" domain={["auto", "auto"]} stroke="var(--muted-foreground)" fontSize={12} tickLine={false} axisLine={false} />
                {data.reps.map((r, i) => (
                  <ReferenceArea key={i} x1={r.t_start} x2={r.t_end} fill={KIND[kind(r)].color} fillOpacity={0.16} ifOverflow="hidden" />
                ))}
                {exercise && <ReferenceLine y={exercise.thresholds.down} stroke="var(--muted-foreground)" strokeDasharray="4 4" label={{ value: "amplitude visée", position: "insideBottomRight", fontSize: 12, fill: "var(--muted-foreground)" }} />}
                <Tooltip
                  formatter={(v) => [`${fmt(Number(v))}°`, "Angle"]} labelFormatter={(t) => `${fmt(Number(t), 1)} s`}
                  contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 13 }} itemStyle={{ color: "var(--foreground)" }}
                />
                <Line dataKey="angle" stroke="var(--foreground)" strokeWidth={1.75} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {data && data.reps.length > 0 && (
        <section>
          <h2 className="text-2xl">Répétition par répétition</h2>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full min-w-[32rem] text-left text-sm">
              <thead className="text-muted-foreground">
                <tr className="border-b [&>th]:py-2 [&>th]:pr-4 [&>th]:font-medium"><th>N°</th><th>Résultat</th><th>Durée</th><th>Angle atteint</th><th>Remarques</th></tr>
              </thead>
              <tbody>
                {data.reps.map((r, i) => (
                  <tr key={i} className="border-b align-top last:border-0 [&>td]:py-2.5 [&>td]:pr-4">
                    <td className="tabular-nums">{r.index ?? "–"}</td>
                    <td className={`font-medium ${KIND[kind(r)].className}`}>{KIND[kind(r)].text}</td>
                    <td className="tabular-nums">{fmt(r.duration, 1)} s</td>
                    <td className="tabular-nums">{fmt(r.min_angle)}°</td>
                    <td>{[r.errors, r.warnings].filter(Boolean).join("; ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {files.length > 0 && (
        <section>
          <h2 className="text-2xl">Télécharger</h2>
          <div className="mt-3 flex flex-wrap gap-2">
            {files.map(([name, label]) => (
              <a key={name} href={api.fileUrl(session.id, name)} download={`${session.exercise}_${name}`} className={buttonClass("outline")}>
                <Download aria-hidden className="size-4" />{label}
              </a>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
