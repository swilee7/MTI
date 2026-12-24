export type Phase = "HAUT" | "DESCENTE" | "BAS" | "REMONTEE";

export interface Exercise {
  name: string;
  display_name: string;
  camera_view: string;
  category: string;
  description: string;
  direction: "decrease" | "increase";
  thresholds: { up: number; down: number; rise: number };
  phase_labels: Record<Phase, string>;
  checks: { label: string; message: string; view: "any" | "front" | "side"; critical: boolean }[];
  has_model: boolean;
}

export interface Summary {
  total_reps: number;
  good_reps: number;
  bad_reps: number;
  partial_reps: number;
  good_rate: number;
  score: number;
  target: string | null;
  duration_s: number;
  mean_rep_duration_s: number | null;
  frequent_errors: [string, number][];
  warnings: [string, number][];
}

export interface Session {
  id: string;
  kind: "live" | "video";
  exercise: string;
  status: "running" | "done" | "error";
  created: string;
  filename?: string;
  progress?: number;
  error?: string;
  ml?: boolean;
  files: string[];
  summary?: Summary;
}

export interface Rep {
  index: number | null;
  t_start: number;
  t_end: number;
  duration: number;
  min_angle: number;
  status: string;
  errors: string | null;
  warnings: string | null;
}

export interface Detail {
  reps: Rep[];
  curve: { t: number; angle: number | null }[];
}

export interface Settings {
  exercise: string;
  sets: number;
  reps: number;
  lite: boolean;
  useMl: boolean;
}

export type LiveMessage =
  | { type: "ready"; session_id: string; camera_view: string; ml: boolean }
  | {
      type: "frame";
      started: boolean;
      state: Phase;
      set: number;
      target_sets: number;
      rep_in_set: number;
      target_reps: number;
      total_reps: number;
      good_reps: number;
      partial_reps: number;
      angle: number | null;
      person: boolean;
      framing: string[];
      notice: { text: string; good: boolean } | null;
      messages: string[];
      new_alerts: string[];
      objective_reached: boolean;
    }
  | { type: "summary"; session_id: string; summary: Summary }
  | { type: "error"; message: string };
export type Frame = Extract<LiveMessage, { type: "frame" }>;

const UNREACHABLE = "Le service d'analyse ne répond pas. Vérifiez qu'il est démarré, puis réessayez.";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new Error(UNREACHABLE);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : UNREACHABLE);
  }
  return res.json();
}

export const api = {
  exercises: () => request<Exercise[]>("/exercises"),
  sessions: () => request<Session[]>("/sessions?limit=100"),
  session: (id: string) => request<Session>(`/sessions/${id}`),
  detail: (id: string) => request<Detail>(`/sessions/${id}/detail`),
  fileUrl: (id: string, name: string) => `/api/sessions/${id}/files/${name}`,
  uploadVideo: (file: File, s: Settings) => {
    const body = new FormData();
    body.set("file", file);
    body.set("exercise", s.exercise);
    body.set("sets", String(s.sets));
    body.set("reps", String(s.reps));
    body.set("lite", String(s.lite));
    body.set("use_ml", String(s.useMl));
    return request<{ session_id: string }>("/videos", { method: "POST", body });
  },
  liveUrl: (s: Settings) => {
    const q = new URLSearchParams({
      exercise: s.exercise, sets: String(s.sets), reps: String(s.reps),
      lite: String(s.lite), use_ml: String(s.useMl), hud: "false",
    });
    return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/live?${q}`;
  },
};
