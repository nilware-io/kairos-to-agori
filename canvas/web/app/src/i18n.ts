// Two UI languages: Greek (el, the default) and American English (en). "auto" follows the browser's
// preferred languages (navigator.languages): the first one we support wins; none supported -> Greek.
// Strings live next to their use as L(greek, english). Shared by the page and the workers. MIT license.

export type Lang = "el" | "en";
export type LangSetting = "auto" | Lang;

let cur: Lang = "el";
let both = false;
/** separator of the two languages in a "both" string (workers send tap texts like this: the page picks) */
export const SEP = "\u241E";

export function detectLang(): Lang {
  const prefs = typeof navigator !== "undefined" ? (navigator.languages?.length ? navigator.languages : [navigator.language]) : [];
  for (const p of prefs) {
    const l = (p || "").toLowerCase();
    if (l.startsWith("el")) return "el";
    if (l.startsWith("en")) return "en";
  }
  return "el";
}

export function resolveLang(s: LangSetting): Lang {
  return s === "auto" ? detectLang() : s;
}

export function setLang(l: Lang) {
  cur = l;
  if (typeof document !== "undefined") document.documentElement.lang = l;
}

export function lang(): Lang { return cur; }

/** pick the string (or node) of the current language; in "both" mode strings carry both (see pick) */
export function L<T>(el: T, en: T): T {
  if (both && typeof el === "string" && typeof en === "string") return (el + SEP + en) as T;
  return cur === "en" ? en : el;
}

/** workers: build texts in both languages while on (tap names/descriptions made once at load) */
export function setBoth(b: boolean) { both = b; }

/** the current language's half of a "both" string (plain strings pass through) */
export function pick(s: string): string {
  const i = s.indexOf(SEP);
  return i < 0 ? s : cur === "en" ? s.slice(i + SEP.length) : s.slice(0, i);
}

/** locale-aware number formatting */
export function num(x: number, digits = 0): string {
  return x.toLocaleString(cur === "en" ? "en-US" : "el-GR", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

/** Errors travel as a code + arguments (workers, the native app) and become text only when the page
 *  renders them, in the language of that moment. The message next to the code is English, for logs. */
export type ErrArgs = Record<string, string | number>;
const ERRORS: Record<string, (a: ErrArgs) => [el: string, en: string]> = {
  not_found: (a) => [`δεν βρέθηκε ${a.url} (HTTP ${a.status}) — ανέβηκε ολόκληρος ο φάκελος;`,
                     `not found: ${a.url} (HTTP ${a.status}) — was the whole folder uploaded?`],
  not_found_html: (a) => [`δεν βρέθηκε ${a.url} (ο server έδωσε σελίδα HTML) — ανέβηκε ολόκληρος ο φάκελος;`,
                          `not found: ${a.url} (the server sent an HTML page) — was the whole folder uploaded?`],
  polyphase_webgpu_only: (a) => [`το ${a.model} (πολυφασικό Mimi ×${a.rate}) τρέχει μόνο σε WebGPU`,
                                 `${a.model} (polyphase Mimi ×${a.rate}) runs on WebGPU only`],
  mlx_simulator: () => ["το MLX χρειάζεται τη GPU μιας πραγματικής συσκευής· ο iOS Simulator δεν υποστηρίζεται",
                        "MLX needs a real device's GPU; the iOS Simulator is not supported"],
  mic_denied: () => ["δεν δόθηκε άδεια για το μικρόφωνο", "microphone permission denied"],
  no_mic: () => ["δεν βρέθηκε μικρόφωνο", "no microphone"],
  no_coreml: () => ["αυτή η έκδοση της εφαρμογής δεν έχει τα μοντέλα Core ML", "this build has no Core ML models"],
};

/** an error that carries a code (see ERRORS); its message is the English text */
export class CodedError extends Error {
  constructor(public code: string, public args: ErrArgs = {}) { super(errText(code, args, "en")); }
}

/** the text of an error code, in the current language (or the one given); unknown codes: the fallback */
export function errText(code: string, args: ErrArgs = {}, l: Lang = cur, fallback?: string): string {
  const f = ERRORS[code];
  return f ? f(args)[l === "en" ? 1 : 0] : fallback ?? code;
}
