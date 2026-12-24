// Small SVG charts of the portal: grouped columns and a median line with its quartile band, both with hover values
import { useState } from 'react'
import { pct } from '../data'

export type Series = { name: string; color: string; values: number[] }

const HALF_W = 640
const H = 250
const PAD = { left: 46, right: 12, top: 22, bottom: 42 }
const innerH = H - PAD.top - PAD.bottom

// Round axis maximum and its ticks (4 to 5 steps of 1, 2, 2.5 or 5 times a power of ten)
function niceTicks(max: number): number[] {
  const raw = (max || 1) / 4
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].find((m) => m * mag >= raw - 1e-9)! * mag
  const out = []
  for (let v = 0; v < max + step - 1e-9; v += step) out.push(Number(v.toPrecision(6)))
  return out
}

export function Legend({ items }: { items: { name: string; color: string; line?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((s) => (
        <span key={s.name}><i className={s.line ? 'line' : ''} style={{ background: s.color }} />{s.name}</span>
      ))}
    </div>
  )
}

// Tooltip placed over the chart at a horizontal share of its width; flips side past the middle
function Tip({ at, title, rows }: { at: number; title: string; rows: { name: string; color?: string; value: string }[] }) {
  return (
    <div className="tip" style={at < 0.5 ? { left: `calc(${at * 100}% + 12px)` } : { right: `calc(${(1 - at) * 100}% + 12px)` }}>
      <strong>{title}</strong>
      {rows.map((r) => (
        <div key={r.name}><i style={{ background: r.color ?? 'transparent' }} /><span>{r.name}</span><b>{r.value}</b></div>
      ))}
    </div>
  )
}

type ColumnsProps = {
  labels: string[]; series: Series[]; xLabel: string; label: string
  format?: (v: number) => string; tipTitle?: (label: string) => string
  wide?: boolean // full-width box: a wider drawing, so its text keeps the size of the half-width charts
}

// Grouped columns: one group per label, one column per series; the numbers are also available as a table
export function Columns({ labels, series, xLabel, label, format = pct, tipTitle = (l) => l, wide }: ColumnsProps) {
  const W = wide ? 1300 : HALF_W
  const innerW = W - PAD.left - PAD.right
  const [hover, setHover] = useState<number | null>(null)
  const ticks = niceTicks(Math.max(...series.flatMap((s) => s.values)))
  const top = ticks[ticks.length - 1]
  const y = (v: number) => PAD.top + innerH * (1 - v / top)
  const band = innerW / labels.length
  const col = Math.min(40, (band * 0.78) / series.length)
  const x0 = (i: number) => PAD.left + band * (i + 0.5) - (col * series.length) / 2
  return (
    <div className="chart">
      {series.length > 1 && <Legend items={series} />}
      <div className="chart-plot" onMouseLeave={() => setHover(null)}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
          {ticks.map((t) => (
            <g key={t}>
              <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
              <text className="tick" x={PAD.left - 8} y={y(t) + 4} textAnchor="end">{format(t)}</text>
            </g>
          ))}
          {labels.map((l, i) => (
            <g key={l} onMouseEnter={() => setHover(i)}>
              <rect className={hover === i ? 'hit on' : 'hit'} x={PAD.left + band * i} y={PAD.top} width={band} height={innerH} />
              {series.map((s, j) => {
                const h = Math.max(0, y(0) - y(s.values[i]))
                const r = Math.min(4, h)
                const x = x0(i) + j * col + 1
                const w = col - 2
                return <path key={s.name} fill={s.color}
                             d={`M${x},${y(0)}v${-(h - r)}q0,${-r} ${r},${-r}h${w - 2 * r}q${r},0 ${r},${r}v${h - r}z`} />
              })}
              <text className="tick" x={PAD.left + band * (i + 0.5)} y={H - PAD.bottom + 17} textAnchor="middle">{l}</text>
            </g>
          ))}
          <line className="base" x1={PAD.left} x2={W - PAD.right} y1={y(0)} y2={y(0)} />
          <text className="axis" x={PAD.left + innerW / 2} y={H - 5} textAnchor="middle">{xLabel}</text>
        </svg>
        {hover != null && (
          <Tip at={(PAD.left + band * (hover + 0.5)) / W} title={tipTitle(labels[hover])}
               rows={series.map((s) => ({ name: s.name, color: s.color, value: format(s.values[hover]) }))} />
        )}
      </div>
      <details className="numbers">
        <summary>Show numbers</summary>
        <table>
          <thead><tr><th>{xLabel}</th>{series.map((s) => <th key={s.name} className="num">{s.name}</th>)}</tr></thead>
          <tbody>{labels.map((l, i) => (
            <tr key={l}><td>{l}</td>{series.map((s) => <td key={s.name} className="num">{format(s.values[i])}</td>)}</tr>
          ))}</tbody>
        </table>
      </details>
    </div>
  )
}

type BandProps = {
  xs: number[]; line: (number | null)[][]; reference: (number | null)[]; counts: number[]
  color: string; refColor: string; name: string; refName: string; label: string; format: (v: number) => string
}

// Median (line) and middle half (band) per day around day 0, against the middle half of a reference group
export function BandLine({ xs, line, reference, counts, color, refColor, name, refName, label, format }: BandProps) {
  const W = HALF_W
  const innerW = W - PAD.left - PAD.right
  const [hover, setHover] = useState<number | null>(null)
  const ticks = niceTicks(Math.max(...line.flat().map((v) => v ?? 0), ...reference.map((v) => v ?? 0)))
  const top = ticks[ticks.length - 1]
  const x = (i: number) => PAD.left + 10 + ((innerW - 20) * i) / (xs.length - 1)
  const y = (v: number | null) => PAD.top + innerH * (1 - (v ?? 0) / top)
  const zero = xs.indexOf(0)
  // Days without enough values have no quartiles; they are left out of the shapes
  const pts = xs.map((_, i) => i).filter((i) => line[i][1] != null)
  const area = [...pts.map((i) => `${x(i)},${y(line[i][2])}`), ...[...pts].reverse().map((i) => `${x(i)},${y(line[i][0])}`)]
  return (
    <div className="chart">
      <Legend items={[{ name: `${name}: median and middle half`, color, line: true },
                      { name: `${refName}: median and middle half`, color: refColor, line: true }]} />
      <div className="chart-plot" onMouseLeave={() => setHover(null)}
           onMouseMove={(e) => {
             const box = e.currentTarget.getBoundingClientRect()
             const at = ((e.clientX - box.left) / box.width) * W
             setHover(Math.max(0, Math.min(xs.length - 1, Math.round(((at - PAD.left - 10) / (innerW - 20)) * (xs.length - 1)))))
           }}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
          {ticks.map((t) => (
            <g key={t}>
              <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
              <text className="tick" x={PAD.left - 8} y={y(t) + 4} textAnchor="end">{format(t)}</text>
            </g>
          ))}
          <rect x={PAD.left + 10} width={innerW - 20} y={y(reference[2])} fill={refColor} opacity={0.12}
                height={Math.max(0, y(reference[0]) - y(reference[2]))} />
          <line x1={PAD.left + 10} x2={W - PAD.right - 10} y1={y(reference[1])} y2={y(reference[1])} stroke={refColor} strokeWidth={2} strokeDasharray="5 4" />
          <polygon points={area.join(' ')} fill={color} opacity={0.18} />
          <polyline points={pts.map((i) => `${x(i)},${y(line[i][1])}`).join(' ')} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" />
          <line className="mark" x1={x(zero)} x2={x(zero)} y1={PAD.top} y2={y(0)} />
          <text className="tick" x={x(zero)} y={PAD.top - 8} textAnchor="middle">first illicit inflow</text>
          {xs.map((d, i) => (d % 7 === 0 || d === 3 || d === -3) && (
            <text key={d} className="tick" x={x(i)} y={H - PAD.bottom + 17} textAnchor="middle">{d > 0 ? `+${d}` : d}</text>
          ))}
          <line className="base" x1={PAD.left} x2={W - PAD.right} y1={y(0)} y2={y(0)} />
          <text className="axis" x={PAD.left + innerW / 2} y={H - 5} textAnchor="middle">Days from the first illicit inflow</text>
          {hover != null && <line className="cross" x1={x(hover)} x2={x(hover)} y1={PAD.top} y2={y(0)} />}
          {hover != null && line[hover][1] != null && <circle className="dot" cx={x(hover)} cy={y(line[hover][1])} r={5} fill={color} />}
        </svg>
        {hover != null && (
          <Tip at={x(hover) / W} title={`Day ${xs[hover] > 0 ? '+' : ''}${xs[hover]}`} rows={[
            { name: `${name}, median`, color, value: line[hover][1] == null ? '–' : format(line[hover][1]!) },
            { name: 'Middle half', value: line[hover][0] == null ? '–' : `${format(line[hover][0]!)} to ${format(line[hover][2]!)}` },
            { name: 'Mules scored that day', value: String(counts[hover]) },
            { name: `${refName}, median`, color: refColor, value: reference[1] == null ? '–' : format(reference[1]) },
          ]} />
        )}
      </div>
    </div>
  )
}
