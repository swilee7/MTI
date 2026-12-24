import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Frame, type LiveMessage, type Settings, type Summary } from "./api";

export type LiveStatus = "idle" | "connecting" | "running" | "stopping" | "done";

function speak(text: string) {
  if (!("speechSynthesis" in window)) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "fr-FR";
  window.speechSynthesis.speak(u);
}

function cameraError(e: unknown): string {
  const name = e instanceof DOMException ? e.name : "";
  if (name === "NotAllowedError") return "Accès à la caméra refusé. Autorisez-la dans la barre d'adresse, puis réessayez.";
  if (name === "NotFoundError") return "Aucune caméra détectée. Branchez-en une ou analysez une vidéo.";
  if (name === "NotReadableError") return "La caméra est déjà utilisée par une autre application.";
  return "La caméra n'a pas pu démarrer.";
}

/** Séance en direct : caméra → JPEG → WebSocket → image annotée. Une image à la fois. */
export function useLive(voice: boolean) {
  const [status, setStatus] = useState<LiveStatus>("idle");
  const [frame, setFrame] = useState<Frame | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ id: string; summary: Summary } | null>(null);
  const [hasImage, setHasImage] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const ws = useRef<WebSocket | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const run = useRef(0);
  const voiceRef = useRef(voice);
  voiceRef.current = voice;

  const release = useCallback(() => {
    run.current++;
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    ws.current?.close();
    ws.current = null;
  }, []);
  useEffect(() => release, [release]);

  const start = useCallback(async (settings: Settings) => {
    release();
    const id = run.current;
    const current = () => run.current === id;
    setStatus("connecting");
    setError(null);
    setResult(null);
    setFrame(null);
    setHasImage(false);

    const fail = (message: string) => {
      if (!current()) return;
      release();
      setError(message);
      setStatus("idle");
    };

    let media: MediaStream;
    try {
      media = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    } catch (e) {
      return fail(cameraError(e));
    }
    if (!current()) return media.getTracks().forEach((t) => t.stop());
    stream.current = media;
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = media;
    try {
      await video.play();
    } catch (e) {
      return fail(cameraError(e));
    }
    if (!current()) return;

    const capture = document.createElement("canvas");
    capture.width = video.videoWidth || 640;
    capture.height = video.videoHeight || 480;
    const ctx = capture.getContext("2d")!;
    ctx.translate(capture.width, 0);
    ctx.scale(-1, 1); // effet miroir

    const socket = new WebSocket(api.liveUrl(settings));
    ws.current = socket;
    let finished = false;
    let announced = false;

    const send = () => {
      if (!current() || socket.readyState !== WebSocket.OPEN) return;
      ctx.drawImage(video, 0, 0, capture.width, capture.height);
      capture.toBlob((blob) => {
        if (blob && current() && socket.readyState === WebSocket.OPEN) socket.send(blob);
      }, "image/jpeg", 0.75);
    };

    socket.onmessage = async (ev: MessageEvent<string | Blob>) => {
      if (!current()) return;
      if (typeof ev.data !== "string") {
        const bitmap = await createImageBitmap(ev.data);
        const canvas = canvasRef.current;
        if (canvas && current()) {
          canvas.width = bitmap.width;
          canvas.height = bitmap.height;
          canvas.getContext("2d")!.drawImage(bitmap, 0, 0);
          setHasImage(true);
        }
        bitmap.close();
        return send();
      }
      const msg = JSON.parse(ev.data) as LiveMessage;
      if (msg.type === "ready") {
        setStatus("running");
        send();
      } else if (msg.type === "frame") {
        setFrame(msg);
        if (voiceRef.current) {
          msg.new_alerts.forEach(speak);
          if (msg.objective_reached && !announced) speak("Objectif atteint");
        }
        announced ||= msg.objective_reached;
      } else if (msg.type === "summary") {
        finished = true;
        setResult({ id: msg.session_id, summary: msg.summary });
        setStatus("done");
        release();
      } else {
        send(); // image illisible : on passe à la suivante
      }
    };
    socket.onclose = (ev) => {
      if (finished) return;
      fail(ev.code === 1008 ? `Connexion refusée : ${ev.reason}.` : "La connexion au service d'analyse a été interrompue. Vérifiez qu'il est démarré, puis relancez la séance.");
    };
  }, [release]);

  const command = (type: "start" | "stop") => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify({ type }));
  };
  const skipFraming = () => command("start");
  const stop = () => {
    setStatus("stopping");
    command("stop");
  };

  return { status, frame, error, result, hasImage, canvasRef, start, stop, skipFraming };
}
