"use client";

export function Seg<T extends string | number>({
  value, options, onChange, label,
}: { value: T; options: { v: T; l: string }[]; onChange: (v: T) => void; label?: string }) {
  return (
    <div className="flex flex-col gap-1.5">
      {label && <span className="text-[12px] text-subtle">{label}</span>}
      <div className="inline-flex w-fit flex-wrap rounded-md border border-line p-0.5">
        {options.map((o) => (
          <button
            key={String(o.v)}
            onClick={() => onChange(o.v)}
            className={`rounded px-2.5 py-1 text-[12.5px] transition-colors ${
              o.v === value ? "bg-accent/15 text-accent" : "text-muted hover:text-text"
            }`}
          >
            {o.l}
          </button>
        ))}
      </div>
    </div>
  );
}

export function Pick<T extends string | number>({
  value, options, onChange, label,
}: { value: T; options: { v: T; l: string }[]; onChange: (v: T) => void; label?: string }) {
  return (
    <label className="flex w-fit flex-col gap-1.5">
      {label && <span className="text-[12px] text-subtle">{label}</span>}
      <select
        value={String(value)}
        onChange={(e) => {
          const o = options.find((x) => String(x.v) === e.target.value);
          if (o) onChange(o.v);
        }}
        className="h-8 min-w-[180px] px-2 text-[13px]"
      >
        {options.map((o) => (
          <option key={String(o.v)} value={String(o.v)}>
            {o.l}
          </option>
        ))}
      </select>
    </label>
  );
}

export function Chips<T extends string>({
  values, options, onChange, label, colors,
}: { values: T[]; options: T[]; onChange: (v: T[]) => void; label?: string; colors?: Record<string, string> }) {
  return (
    <div className="flex flex-col gap-1.5">
      {label && <span className="text-[12px] text-subtle">{label}</span>}
      <div className="flex flex-wrap gap-1.5">
        {options.map((o) => {
          const on = values.includes(o);
          return (
            <button
              key={o}
              onClick={() => onChange(on ? values.filter((x) => x !== o) : [...values, o])}
              className={`flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[12px] transition-colors ${
                on ? "border-accent/50 bg-accent/[0.06] text-text" : "border-line text-subtle hover:text-muted"
              }`}
            >
              {colors && <span className="h-1.5 w-1.5 rounded-full" style={{ background: on ? colors[o] ?? "#a1a1aa" : "#3f3f46" }} />}
              {o}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export const SPLIT_OPT = [
  { v: "holdout" as const, l: "Data uji 2025-2026" },
  { v: "val" as const, l: "Validasi 2020-2024" },
];
