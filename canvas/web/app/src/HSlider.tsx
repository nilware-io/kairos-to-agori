// A Slider that does not steal vertical page scrolls on touch screens: a touch only changes the value once
// it is clearly horizontal (or is a tap); a vertical swipe scrolls the page as usual. Mouse and keyboard
// behave exactly like MUI's Slider. MIT license.
import { useRef } from "react";
import { Box, Slider, type SliderProps } from "@mui/material";

const SLOP = 8;   // px of movement before deciding between "scroll" and "slide"

type Props = Omit<SliderProps, "onChange" | "value"> & {
  value: number; min: number; max: number; step: number;
  onChange: (e: Event | React.SyntheticEvent | null, v: number | number[]) => void;
};

export function HSlider(props: Props) {
  const { value, min, max, step, onChange, disabled } = props;
  const box = useRef<HTMLDivElement>(null);
  const t = useRef<{ x: number; y: number; mode: "pending" | "slide" | "scroll" } | null>(null);

  const valueAt = (x: number) => {
    const r = box.current!.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (x - r.left) / Math.max(1, r.width)));
    const v = min + Math.round((f * (max - min)) / step) * step;
    return +Math.min(max, Math.max(min, v)).toFixed(6);
  };
  const set = (x: number) => { const v = valueAt(x); if (v !== value) onChange(null, v); };

  return (
    <Box ref={box} sx={{ touchAction: "pan-y", width: "100%" }}
      // capture phase: the Slider never sees the touch start, so it cannot jump on a scroll
      onTouchStartCapture={(e) => {
        if (disabled) return;
        const p = e.touches[0];
        t.current = { x: p.clientX, y: p.clientY, mode: "pending" };
        e.stopPropagation();
      }}
      onTouchMoveCapture={(e) => {
        const s = t.current; if (!s || s.mode === "scroll") return;
        const p = e.touches[0], dx = p.clientX - s.x, dy = p.clientY - s.y;
        if (s.mode === "pending") {
          if (Math.abs(dy) > SLOP && Math.abs(dy) >= Math.abs(dx)) { s.mode = "scroll"; return; }
          if (Math.abs(dx) > SLOP) s.mode = "slide"; else return;
        }
        e.stopPropagation();
        set(p.clientX);
      }}
      onTouchEndCapture={(e) => {
        const s = t.current; t.current = null;
        if (!s) return;
        e.stopPropagation();
        if (s.mode === "pending") set(e.changedTouches[0].clientX);   // a tap: jump there
        if (s.mode !== "scroll") e.preventDefault();                   // no emulated mouse click after it
      }}
      onTouchCancelCapture={() => { t.current = null; }}>
      <Slider {...props} value={value} onChange={(ev, v) => onChange(ev, v as number)} />
    </Box>
  );
}
