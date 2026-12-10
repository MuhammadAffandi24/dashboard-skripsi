export function idn(x: number | null | undefined, d = 2): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  return x.toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
}

export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || Number.isNaN(p)) return "–";
  return p < 0.001 ? "< 0,001" : idn(p, 3);
}

export function bintang(p: number | null | undefined): string {
  if (p === null || p === undefined) return "";
  return p < 0.001 ? "***" : p < 0.01 ? "**" : p < 0.05 ? "*" : "";
}

export function fmtCell(v: unknown, fmt: string): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "number") {
    switch (fmt) {
      case "int": return idn(v, 0);
      case "num1": return idn(v, 1);
      case "num2": return idn(v, 2);
      case "num3": return idn(v, 3);
      case "num4": return idn(v, 4);
      case "p":
      case "pn": return fmtP(v);
      case "sci": return v.toExponential(2).replace(".", ",");
      default: return idn(v, 2);
    }
  }
  return String(v);
}

export const H_LABEL: Record<number, string> = {
  1: "H+1 (harian)", 5: "H+5 (mingguan)", 22: "H+22 (bulanan)", 65: "H+65 (kuartalan)", 130: "H+130 (semesteran)", 260: "H+260 (tahunan)",
};
export const HORIZONS = [1, 5, 22, 65, 130, 260];
export const REZIM = ["Bullish", "Bearish", "Crisis"] as const;
export const REZIM_LABEL: Record<string, string> = { Bullish: "Bullish", Bearish: "Bearish", Crisis: "Krisis" };
export const REZIM_WARNA: Record<string, string> = { Bullish: "#34d399", Bearish: "#fbbf24", Crisis: "#f87171" };
export const PEND_WARNA: Record<string, string> = {
  RW: "#a1a1aa", HM: "#52525b", TopDown: "#60a5fa", "TopDown-Rezim": "#a78bfa", Individual: "#fbbf24", Global: "#34d399",
};
export const SERI = ["#34d399", "#60a5fa", "#fbbf24", "#a78bfa", "#f87171", "#22d3ee", "#f472b6", "#a3e635"];
