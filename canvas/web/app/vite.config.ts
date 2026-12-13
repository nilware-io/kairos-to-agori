// Dev server: https (mic + WebGPU need a secure context on iPhone), LAN-visible, hot reload,
// and a tiny telemetry sink: POST /telemetry appends JSON lines to telemetry.jsonl.
import { defineConfig, Plugin } from "vite";
import react from "@vitejs/plugin-react";
import basicSsl from "@vitejs/plugin-basic-ssl";
import fs from "node:fs";
import path from "node:path";

function telemetry(): Plugin {
  const file = path.resolve(__dirname, "telemetry.jsonl");
  return {
    name: "telemetry",
    configurePreviewServer(server) { sink(server.middlewares); },
    configureServer(server) { sink(server.middlewares); },
  };
  function sink(mw: any) {
    {
      mw.use((req: any, res: any, next: any) => {        // <any sub-path>/telemetry
        if (!req.url?.split("?")[0].endsWith("/telemetry")) return next();
        if (req.method !== "POST") { res.statusCode = 405; res.end(); return; }
        let body = "";
        req.on("data", (c) => { body += c; if (body.length > 1 << 20) req.destroy(); });
        req.on("end", () => {
          try {
            const ip = req.socket.remoteAddress;
            const lines = (JSON.parse(body) as unknown[]).map((e) => JSON.stringify({ ip, rx: Date.now(), ...(e as object) }));
            fs.appendFileSync(file, lines.join("\n") + "\n");
            res.statusCode = 204;
          } catch { res.statusCode = 400; }
          res.end();
        });
      });
    }
  }
}

export default defineConfig({
  base: "./",   // relative URLs: the build works from any sub-path
  plugins: [react(), basicSsl(), telemetry()],
  server: { host: true, port: 5173, fs: { allow: [".."] } },
  worker: { format: "es" },
  build: { target: "es2022", assetsDir: "app" },
});
