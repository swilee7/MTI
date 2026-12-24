import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Moon, Sun } from "lucide-react";
import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Link, NavLink, Route, Routes } from "react-router";
import "./index.css";
import { buttonClass } from "./components/ui/button";
import { cn } from "./lib/utils";
import { HistoryPage, SessionPage } from "./pages/history";
import { LivePage } from "./pages/live";
import { VideoPage } from "./pages/video";

const client = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } });
const NAV = [["/", "Séance"], ["/video", "Vidéo"], ["/historique", "Historique"]] as const;

function ThemeButton() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const toggle = () => {
    document.documentElement.classList.toggle("dark", !dark);
    localStorage.setItem("theme", dark ? "light" : "dark");
    setDark(!dark);
  };
  return (
    <button type="button" onClick={toggle} aria-label={dark ? "Passer en thème clair" : "Passer en thème sombre"} className={buttonClass("ghost", "size-11 px-0")}>
      {dark ? <Sun aria-hidden className="size-4" /> : <Moon aria-hidden className="size-4" />}
    </button>
  );
}

function App() {
  return (
    <div className="mx-auto flex min-h-dvh max-w-[88rem] flex-col px-4 sm:px-6 lg:px-10">
      <a href="#contenu" className="sr-only focus:not-sr-only focus:absolute focus:z-10 focus:bg-card focus:p-3">Aller au contenu</a>
      <header className="flex h-16 items-center gap-2 sm:gap-6">
        <Link to="/" className="mr-auto font-display text-2xl font-semibold">Coach<span className="hidden sm:inline"> sportif virtuel</span></Link>
        <nav aria-label="Navigation principale" className="flex">
          {NAV.map(([to, label]) => (
            <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => cn(
              "inline-flex min-h-11 items-center border-b-2 border-transparent px-3 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground",
              isActive && "border-primary text-foreground",
            )}>{label}</NavLink>
          ))}
        </nav>
        <ThemeButton />
      </header>
      <main id="contenu" className="flex-1 py-4 lg:py-6">
        <Routes>
          <Route path="/" element={<LivePage />} />
          <Route path="/video" element={<VideoPage />} />
          <Route path="/historique" element={<HistoryPage />} />
          <Route path="/historique/:id" element={<SessionPage />} />
          <Route path="*" element={<p>Page introuvable. <Link to="/" className="underline">Revenir à la séance</Link></p>} />
        </Routes>
      </main>
      <footer className="border-t py-5 text-xs leading-relaxed text-muted-foreground">
        Conseils d'exécution, pas un avis médical. En cas de douleur, arrêtez l'exercice et consultez un professionnel de santé.
      </footer>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode><QueryClientProvider client={client}><BrowserRouter><App /></BrowserRouter></QueryClientProvider></StrictMode>,
);
