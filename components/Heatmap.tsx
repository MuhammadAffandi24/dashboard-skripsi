export type Cell = { text?: string; bg: string; title?: string; strong?: boolean };

export default function Heatmap({
  rows, cols, cells, rowLabel, colLabel, minCol = 64, rowW = 96, small,
}: {
  rows: string[]; cols: string[]; cells: Cell[][]; rowLabel?: string; colLabel?: string; minCol?: number; rowW?: number; small?: boolean;
}) {
  return (
    <div className="overflow-x-auto">
      {colLabel && <div className="mb-1 text-[12px] text-subtle" style={{ paddingLeft: rowW }}>{colLabel}</div>}
      <div className="grid gap-[3px]" style={{ gridTemplateColumns: `${rowW}px repeat(${cols.length}, minmax(${minCol}px, 1fr))` }}>
        <div className="text-[11.5px] text-subtle">{rowLabel}</div>
        {cols.map((c) => (
          <div key={c} className="num truncate pb-1 text-center text-[11.5px] text-subtle">{c}</div>
        ))}
        {rows.map((r, i) => (
          <div key={r} className="contents">
            <div className="num flex items-center truncate pr-2 text-[12px] text-muted">{r}</div>
            {cols.map((c, j) => {
              const x = cells[i]?.[j];
              return (
                <div
                  key={c}
                  title={x?.title}
                  className={`num flex items-center justify-center rounded-[3px] ${small ? "h-7 text-[10.5px]" : "h-9 text-[11.5px]"} ${
                    x?.strong ? "font-semibold text-text" : "text-text/85"
                  }`}
                  style={{ background: x?.bg ?? "#18181b" }}
                >
                  {x?.text ?? ""}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
