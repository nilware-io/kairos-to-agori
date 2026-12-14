// safetensors reader. Tensors are converted to Float32Array lazily (on first .data access) and the
// conversion can be dropped again (release()), so a stage only ever holds f32 copies of the weights it
// uploads, one at a time — matters on phones. f16/bf16/f32/i64/i32/u8 supported. MIT license.

let F16: Float32Array | null = null;
function f16table(): Float32Array {
  if (F16) return F16;
  F16 = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    F16[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return F16;
}

export class Tensor {
  private conv: Float32Array | Int32Array | null = null;
  constructor(public shape: number[], public dtype: string, readonly bytes: Uint8Array, public name: string) {}
  get byteLength() { return this.shape.reduce((x, y) => x * y, 1) * 4; }
  get data(): Float32Array | Int32Array {
    if (!this.conv) this.conv = convert(this.dtype, this.bytes, this.shape.reduce((x, y) => x * y, 1), this.name);
    return this.conv;
  }
  release() { this.conv = null; }
}
export type Tensors = Map<string, Tensor>;

function convert(dtype: string, b: Uint8Array, cnt: number, name: string): Float32Array | Int32Array {
  // copy out to an aligned buffer first: tensor offsets in the file need not be aligned
  const al = (_bytesPerElem: number) => b.slice().buffer;
  switch (dtype) {
    case "F32": return new Float32Array(al(4));
    case "F16": {
      const t = f16table(), h = new Uint16Array(al(2)), out = new Float32Array(cnt);
      for (let i = 0; i < cnt; i++) out[i] = t[h[i]];
      return out;
    }
    case "BF16": {
      const h = new Uint16Array(al(2)), u = new Uint32Array(cnt);
      for (let i = 0; i < cnt; i++) u[i] = h[i] << 16;
      return new Float32Array(u.buffer);
    }
    case "I64": {
      const h = new BigInt64Array(al(8)), out = new Int32Array(cnt);
      for (let i = 0; i < cnt; i++) out[i] = Number(h[i]);
      return out;
    }
    case "I32": case "U32": return new Int32Array(al(4));
    case "U8": case "BOOL": return Int32Array.from(b);
    default: throw new Error(`dtype ${dtype} (${name})`);
  }
}

export function readSafetensors(buf: ArrayBuffer): Tensors {
  const dv = new DataView(buf);
  const n = Number(dv.getBigUint64(0, true));
  if (!(n > 0 && n < buf.byteLength)) throw new Error("not a safetensors file (bad header length)");
  const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const base = 8 + n;
  const out: Tensors = new Map();
  for (const [k, v] of Object.entries<any>(hdr)) {
    if (k === "__metadata__") continue;
    const [a, b] = v.data_offsets as [number, number];
    out.set(k, new Tensor(v.shape, v.dtype, new Uint8Array(buf, base + a, b - a), k));
  }
  return out;
}
