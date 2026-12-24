import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// En développement comme en production, le navigateur ne parle qu'à l'interface :
// /api est relayé vers le service d'analyse (nginx fait de même dans Docker).
const proxy = {
  "/api": {
    target: process.env.API_URL ?? "http://127.0.0.1:8000",
    ws: true,
    rewrite: (path: string) => path.replace(/^\/api/, ""),
  },
};
const server = { host: "127.0.0.1", port: 8501, strictPort: true, proxy };

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server,
  preview: server,
});
