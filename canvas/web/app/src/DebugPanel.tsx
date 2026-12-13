// Debug panel: switch taps on per pipeline stage and see every internal state live. A tap that is off costs
// nothing in the GPU stages (see gpu/runtime.ts Taps). MIT license.
import { useEffect, useMemo, useState } from "react";
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, Card, CardContent, Checkbox, Chip, FormControl,
  FormControlLabel, InputLabel, MenuItem, Select, Stack, Typography,
} from "@mui/material";
import type { Kind, TapInfo } from "./types.ts";
import { TapBus, TapView } from "./TapViews.tsx";
import { L, pick } from "./i18n.ts";

const STAGE = (): Record<Kind, string> => ({
  encode: L("Mimi encoder (μικρόφωνο → κωδικοί)", "Mimi encoder (microphone → codes)"),
  model: L("μοντέλο (καμβάς)", "model (canvas)"),
  decode: L("Mimi decoder (κωδικοί → ηχεία)", "Mimi decoder (codes → speakers)"),
});

export function DebugPanel({ lists, bus, active, setActive, every, setEvery, running, frames }: {
  lists: Partial<Record<Kind, TapInfo[]>>; bus: TapBus;
  active: string[]; setActive: (a: string[]) => void; every: number; setEvery: (n: number) => void;
  running: boolean; frames: Partial<Record<Kind, number>>;
}) {
  const kinds = (["encode", "model", "decode"] as Kind[]).filter((k) => lists[k]);
  const on = useMemo(() => new Set(active), [active]);
  const toggle = (names: string[], v: boolean) => {
    const s = new Set(active); names.forEach((n) => (v ? s.add(n) : s.delete(n))); setActive([...s]);
  };
  const [open, setOpen] = useState<string | false>(false);
  const none = kinds.every((k) => !(lists[k]?.length));
  useEffect(() => { if (!open && kinds.length) setOpen(kinds[0]); }, [kinds.length]);   // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <Stack spacing={2}>
      <Card variant="outlined"><CardContent><Stack spacing={1}>
        <Typography variant="body2">
          {L(`Κάθε στάδιο έχει σημεία παρακολούθησης (taps) στα κρίσιμα σημεία του κυκλώματος. Ένα κλειστό tap δεν κοστίζει τίποτα·
          ένα ανοιχτό αντιγράφει τον buffer της GPU μετά από εκείνη την πράξη και τον στέλνει εδώ. Άνοιξε λίγα κάθε φορά σε κινητό.`,
            `Each stage has monitoring points (taps) at the key points of the pipeline. A tap that is off costs nothing;
          one that is on copies the GPU buffer after that operation and sends it here. On a phone, turn on only a few at a time.`)}
        </Typography>
        <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
          <FormControl size="small" sx={{ minWidth: 150 }}>
            <InputLabel>{L("ανάγνωση", "read")}</InputLabel>
            <Select label={L("ανάγνωση", "read")} value={every} onChange={(e) => setEvery(+e.target.value)}>
              {[1, 2, 5, 10, 25].map((n) => <MenuItem key={n} value={n}>{n === 1 ? L("κάθε καρέ (προεπιλογή)", "Every frame (default)") : L(`κάθε ${n} καρέ`, `Every ${n} frames`)}</MenuItem>)}
            </Select>
          </FormControl>
          <Button size="small" onClick={() => setActive([])} disabled={!active.length}>{L("όλα κλειστά", "All off")}</Button>
          <Chip size="small" label={L(`${active.length} ανοιχτά`, `${active.length} on`)} color={active.length ? "warning" : "default"} />
          {!running && <Typography variant="caption" color="text.secondary">{L("Ξεκίνα (Έναρξη ή Δείγμα) για να έρθουν δεδομένα.", "Press Start or Sample to receive data.")}</Typography>}
        </Stack>
      </Stack></CardContent></Card>
      {none && <Alert severity="info">{L("Τα taps υπάρχουν μόνο στο backend WebGPU (και όχι στο μοντέλο poc1, που τρέχει σε WASM).", "Taps exist only in the WebGPU backend (and not in the poc1 model, which runs in WASM).")}</Alert>}
      {kinds.map((k) => {
        const list = lists[k] ?? [];
        if (!list.length) return null;
        const groups = [...new Set(list.map((t) => t.group))];
        const nOn = list.filter((t) => on.has(t.name)).length;
        return (
          <Accordion key={k} expanded={open === k} onChange={(_, x) => setOpen(x ? k : false)} disableGutters variant="outlined">
            <AccordionSummary expandIcon={<span>▾</span>}>
              <Stack direction="row" spacing={1} alignItems="center">
                <Typography>{STAGE()[k]}</Typography>
                <Chip size="small" label={`${nOn}/${list.length}`} />
                {frames[k] !== undefined && nOn > 0 && <Typography variant="caption" color="text.secondary">{L("καρέ", "frame")} {frames[k]}</Typography>}
              </Stack>
            </AccordionSummary>
            <AccordionDetails><Stack spacing={2}>
              {groups.map((gname) => {
                const ts = list.filter((t) => t.group === gname);
                const all = ts.every((t) => on.has(t.name));
                return (
                  <Box key={gname}>
                    <FormControlLabel label={<Typography variant="subtitle1">{pick(gname)}</Typography>}
                      control={<Checkbox checked={all} indeterminate={!all && ts.some((t) => on.has(t.name))} onChange={(e) => toggle(ts.map((t) => t.name), e.target.checked)} />} />
                    <Stack spacing={1.5} sx={{ pl: 1 }}>
                      {ts.map((t) => (
                        <Box key={t.name}>
                          <FormControlLabel control={<Checkbox size="small" checked={on.has(t.name)} onChange={(e) => toggle([t.name], e.target.checked)} />}
                            label={<Typography variant="body2"><code>{t.name}</code> — {pick(t.desc)}</Typography>} />
                          {on.has(t.name) && <TapView info={t} bus={bus} />}
                        </Box>
                      ))}
                    </Stack>
                  </Box>
                );
              })}
            </Stack></AccordionDetails>
          </Accordion>
        );
      })}
    </Stack>
  );
}
