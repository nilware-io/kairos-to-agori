import "./telemetry.ts";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createTheme, CssBaseline, ThemeProvider, useMediaQuery } from "@mui/material";
import { useState } from "react";
import App from "./App.tsx";
import { resolveLang, setLang, type LangSetting } from "./i18n.ts";

const TITLE = { el: "Καιρός · το αγόρι", en: "Kairos · the boy" };

function Root() {
  const dark = useMediaQuery("(prefers-color-scheme: dark)");
  const theme = createTheme({ palette: { mode: dark ? "dark" : "light" } });
  // language: ?lang=en|el overrides; else the saved choice; default "auto" (browser languages, Greek fallback)
  const [langSet, setLangSetState] = useState<LangSetting>(() => {
    const q = new URLSearchParams(location.search).get("lang");
    if (q === "el" || q === "en" || q === "auto") return q;
    try { return (JSON.parse(localStorage.getItem("kairos.lang") ?? '"auto"') as LangSetting); } catch { return "auto"; }
  });
  const setLangSet = (l: LangSetting) => { setLangSetState(l); localStorage.setItem("kairos.lang", JSON.stringify(l)); };
  const lang = resolveLang(langSet);
  setLang(lang);                       // before the tree renders: L() reads it
  document.title = TITLE[lang];
  return <ThemeProvider theme={theme}><CssBaseline /><App langSet={langSet} setLangSet={setLangSet} /></ThemeProvider>;
}
// PWA: offline app shell (production builds only; the dev server hot-reloads)
if (import.meta.env.PROD && "serviceWorker" in navigator) {
  window.addEventListener("load", () => navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => {}));
}
// no StrictMode double-mount: it would spawn every worker (and download every model) twice
createRoot(document.getElementById("root")!).render(<Root />);
void StrictMode;
