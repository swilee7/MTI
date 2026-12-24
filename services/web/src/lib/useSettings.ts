import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api, type Settings } from "./api";

const KEY = "seance";
const DEFAULTS: Settings = { exercise: "squat", sets: 3, reps: 12, lite: false, useMl: true };

/** Exercices disponibles + dernière configuration utilisée (gardée dans le navigateur). */
export function useSettings() {
  const query = useQuery({ queryKey: ["exercises"], queryFn: api.exercises });
  const [settings, setSettings] = useState<Settings>(() => {
    try {
      return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) ?? "{}") };
    } catch {
      return DEFAULTS;
    }
  });
  useEffect(() => localStorage.setItem(KEY, JSON.stringify(settings)), [settings]);
  const exercise = query.data?.find((e) => e.name === settings.exercise) ?? query.data?.[0];
  return { ...query, exercises: query.data, exercise, settings: { ...settings, exercise: exercise?.name ?? settings.exercise }, setSettings };
}
