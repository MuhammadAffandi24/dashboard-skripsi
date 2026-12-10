function hex(h: string) {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function mix(a: string, b: string, t: number) {
  const A = hex(a), B = hex(b);
  const c = A.map((v, i) => Math.round(v + (B[i] - v) * Math.max(0, Math.min(1, t))));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
const BASE = "#18181b";
/** -1..1 → merah..netral..hijau */
export function divergen(t: number, neg = "#f87171", pos = "#34d399") {
  if (Number.isNaN(t)) return BASE;
  return t < 0 ? mix(BASE, neg, Math.min(1, -t) * 0.85) : mix(BASE, pos, Math.min(1, t) * 0.85);
}
/** 0..1 → netral..warna */
export function sekuensial(t: number, c = "#60a5fa") {
  if (Number.isNaN(t)) return BASE;
  return mix(BASE, c, Math.max(0, Math.min(1, t)) * 0.9);
}
