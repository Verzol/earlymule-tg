// Daily rank of one account per model on a log axis (rank 1 on top), drawn up to the replay day, with alerts and milestones
import { useState } from 'react'
import { Legend } from './charts'

export type RankSeries = { name: string; color: string; ranks: Record<string, number>; alerts: number[] }
export type Milestone = { day: number; label: string }

const W = 1000
const H = 250
const PAD = { left: 60, right: 20, top: 34, bottom: 40 }
const TICKS = [1, 10, 100, 1000, 10000]
const MAX = 30000
const STAR = 'M0,-9L2.6,-3.1L9,-2.8L4,1.3L5.6,7.6L0,4L-5.6,7.6L-4,1.3L-9,-2.8L-2.6,-3.1Z'

type Props = { series: RankSeries[]; first: number; last: number; day: number; marks: Milestone[]; onPick: (day: number) => void }

export function RankChart({ series, first, last, day, marks, onPick }: Props) {
  const [hover, setHover] = useState<number | null>(null)
  const x = (d: number) => PAD.left + ((W - PAD.left - PAD.right) * (d - first)) / (last - first)
  const y = (r: number) => PAD.top + ((H - PAD.top - PAD.bottom) * Math.log10(r)) / Math.log10(MAX)
  const dayAt = (e: React.MouseEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const at = ((e.clientX - box.left) / box.width) * W
    return Math.max(first, Math.min(last, Math.round(first + ((at - PAD.left) / (W - PAD.left - PAD.right)) * (last - first))))
  }
  const at = hover != null ? x(hover) / W : 0
  return (
    <div className="chart">
      <Legend items={series.map((s) => ({ name: s.name, color: s.color, line: true }))} />
      <div className="chart-plot pickable" onMouseLeave={() => setHover(null)} onMouseMove={(e) => setHover(dayAt(e))}
           onClick={(e) => onPick(dayAt(e))}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Daily rank of the account per model">
          <rect className="alert-zone" x={PAD.left} width={W - PAD.left - PAD.right} y={y(1) - 10} height={y(10) - y(1) + 10} />
          {TICKS.map((t) => (
            <g key={t}>
              <line className={t === 10 ? 'limit' : 'grid'} x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
              <text className="tick" x={PAD.left - 8} y={y(t) + 4} textAnchor="end">{t.toLocaleString('en-US')}</text>
            </g>
          ))}
          {/* Labels of milestones a few days apart lean away from each other */}
          {marks.map((m, i) => {
            const crowded = i + 1 < marks.length && marks[i + 1].day - m.day < 5
            return (
              <g key={m.label}>
                <line className="mark" x1={x(m.day)} x2={x(m.day)} y1={PAD.top - 12} y2={H - PAD.bottom} />
                <text className="tick" x={x(m.day)} y={PAD.top - 18} textAnchor={crowded ? 'end' : 'start'}>{m.label}</text>
              </g>
            )
          })}
          {series.map((s, j) => {
            // Alerts of several models on one day stand side by side
            const shift = (d: number) => (series.filter((o) => o.alerts.includes(d)).length > 1 ? (j - (series.length - 1) / 2) * 13 : 0)
            const pts = Object.entries(s.ranks).map(([d, r]) => [Number(d), r]).filter(([d]) => d <= day)
            return (
              <g key={s.name}>
                <polyline points={pts.map(([d, r]) => `${x(d)},${y(r)}`).join(' ')} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
                {s.alerts.filter((d) => d <= day && s.ranks[d] != null).map((d) => (
                  <path key={d} className="star" d={STAR} fill={s.color} transform={`translate(${x(d) + shift(d)},${y(s.ranks[d])})`} />
                ))}
              </g>
            )
          })}
          <line className="today" x1={x(day)} x2={x(day)} y1={PAD.top - 12} y2={H - PAD.bottom} />
          {Array.from({ length: Math.floor((last - first) / 5) + 1 }, (_, i) => first + i * 5).map((d) => (
            <text key={d} className="tick" x={x(d)} y={H - PAD.bottom + 17} textAnchor="middle">{d}</text>
          ))}
          <text className="axis" x={PAD.left + (W - PAD.left - PAD.right) / 2} y={H - 5} textAnchor="middle">Day</text>
        </svg>
        {hover != null && hover <= day && (
          <div className="tip" style={at < 0.5 ? { left: `calc(${at * 100}% + 12px)` } : { right: `calc(${(1 - at) * 100}% + 12px)` }}>
            <strong>Day {hover}</strong>
            {series.map((s) => (
              <div key={s.name}><i style={{ background: s.color }} /><span>{s.name}{s.alerts.includes(hover) ? ', alert' : ''}</span>
                <b>{s.ranks[hover]?.toLocaleString('en-US') ?? 'not scored'}</b></div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
