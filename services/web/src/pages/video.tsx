import { useMutation, useQuery } from "@tanstack/react-query";
import { FileVideo, Upload } from "lucide-react";
import { useState, type DragEvent } from "react";
import { Report } from "@/components/report";
import { Setup } from "@/components/setup";
import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/notice";
import { api } from "@/lib/api";
import { useSettings } from "@/lib/useSettings";
import { cn, fmt, pct } from "@/lib/utils";

const ACCEPT = [".mp4", ".avi", ".mov", ".mkv"];

export function VideoPage() {
  const { exercises, settings, setSettings, error: loadError, refetch } = useSettings();
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const upload = useMutation({ mutationFn: (f: File) => api.uploadVideo(f, settings) });
  const id = upload.data?.session_id;
  const session = useQuery({
    queryKey: ["session", id],
    queryFn: () => api.session(id!),
    enabled: !!id,
    refetchInterval: (q) => (q.state.data && q.state.data.status !== "running" ? false : 700),
  });
  const data = session.data;
  const running = upload.isPending || (!!id && !session.error && (!data || data.status === "running"));
  const progress = data?.progress ?? 0;

  if (loadError) return <Notice tone="error" action={<Button variant="outline" onClick={() => refetch()}>Réessayer</Button>}>{loadError.message}</Notice>;
  if (!exercises) return <p role="status" className="text-sm text-muted-foreground">Chargement des exercices…</p>;

  const choose = (f: File | undefined) => {
    if (!f) return;
    const ok = ACCEPT.some((ext) => f.name.toLowerCase().endsWith(ext));
    setFileError(ok ? null : "Format non pris en charge. Choisissez un fichier MP4, AVI, MOV ou MKV.");
    if (ok) {
      setFile(f);
      upload.reset();
    }
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (!running) choose(e.dataTransfer.files[0]);
  };
  const error = fileError ?? upload.error?.message ?? session.error?.message ?? (data?.status === "error" ? `L'analyse a échoué : ${data.error}` : null);

  return (
    <div className="grid gap-6 md:grid-cols-[minmax(0,1fr)_18rem] lg:grid-cols-[minmax(0,1fr)_21rem] lg:gap-10">
      <div className="min-w-0 space-y-6">
        <h1 className="text-4xl">Analyser une vidéo</h1>
        <label
          onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}
          className={cn(
            "flex min-h-36 cursor-pointer items-center gap-4 rounded-lg border-2 border-dashed border-input bg-card p-6 transition-colors hover:border-foreground has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ring",
            over && "border-foreground bg-muted", running && "cursor-not-allowed opacity-60",
          )}
        >
          <input type="file" className="sr-only" accept={ACCEPT.join(",")} disabled={running} onChange={(e) => choose(e.target.files?.[0])} />
          {file ? <FileVideo aria-hidden className="size-8 shrink-0" /> : <Upload aria-hidden className="size-8 shrink-0 text-muted-foreground" />}
          <span className="min-w-0">
            <span className="block truncate font-medium">{file ? file.name : "Choisir une vidéo ou la déposer ici"}</span>
            <span className="text-sm text-muted-foreground">{file ? `${fmt(file.size / 1e6, 1)} Mo` : "MP4, AVI, MOV ou MKV. Le fichier d'origine est supprimé après l'analyse."}</span>
          </span>
        </label>
        {error && <Notice tone="error">{error}</Notice>}
        {running && (
          <div>
            <p role="status" className="mb-2 text-sm">{upload.isPending ? "Envoi de la vidéo…" : "Analyse en cours…"} <span className="tabular-nums">{!upload.isPending && pct(progress)}</span></p>
            <div role="progressbar" aria-label="Analyse de la vidéo" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)} className="h-2 overflow-hidden rounded-full bg-muted">
              <div className="h-full origin-left bg-primary transition-transform duration-500" style={{ transform: `scaleX(${progress})` }} />
            </div>
          </div>
        )}
        {data?.status === "done" && (
          <>
            {data.files.includes("annotated.mp4") && <video key={data.id} controls playsInline src={api.fileUrl(data.id, "annotated.mp4")} className="max-h-[70dvh] w-full rounded-lg bg-[#0f172a]" />}
            <Report session={data} exercise={exercises.find((e) => e.name === data.exercise)} />
          </>
        )}
      </div>
      <aside aria-label="Réglages" className="space-y-6">
        <Setup exercises={exercises} value={settings} onChange={setSettings} target={false} />
        <Button className="min-h-13 w-full text-base" disabled={!file || running} onClick={() => file && upload.mutate(file)}>Analyser la vidéo</Button>
      </aside>
    </div>
  );
}
