// Animated life of one illustrative mule: money in, end-of-day scoring, alert, money out; early vs late alert
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import { Button } from '@arclux/arc-ui-react/Button'
import { SegmentedControl } from '@arclux/arc-ui-react/SegmentedControl'
import { Option } from '@arclux/arc-ui-react/Option'

type Node = { id: string; x: number; y: number; label: string; kind: 'source' | 'mule' | 'exit' | 'normal' }
type Move = { from: string; to: string; illicit: boolean }

const NODES: Node[] = [
  { id: 's1', x: 110, y: 70, label: 'Source', kind: 'source' },
  { id: 's2', x: 110, y: 180, label: 'Source', kind: 'source' },
  { id: 's3', x: 110, y: 290, label: 'Source', kind: 'source' },
  { id: 'm', x: 480, y: 180, label: 'Mule', kind: 'mule' },
  { id: 'e1', x: 850, y: 110, label: 'Exit', kind: 'exit' },
  { id: 'e2', x: 850, y: 250, label: 'Exit', kind: 'exit' },
  { id: 'n1', x: 300, y: 28, label: '', kind: 'normal' },
  { id: 'n2', x: 660, y: 28, label: '', kind: 'normal' },
  { id: 'n3', x: 300, y: 332, label: '', kind: 'normal' },
  { id: 'n4', x: 660, y: 332, label: '', kind: 'normal' },
]
const AT = Object.fromEntries(NODES.map((n) => [n.id, n]))

// Transfers of each day: onset on day 2, first illicit outflow on day 4, case ends on day 5
const DAYS: Move[][] = [
  [{ from: 'n1', to: 'n2', illicit: false }, { from: 'n3', to: 'm', illicit: false }, { from: 'm', to: 'n4', illicit: false }],
  [{ from: 's1', to: 'm', illicit: true }, { from: 's2', to: 'm', illicit: true }, { from: 'n1', to: 'n2', illicit: false }],
  [{ from: 's3', to: 'm', illicit: true }, { from: 'n3', to: 'n4', illicit: false }],
  [{ from: 'm', to: 'e1', illicit: true }, { from: 'm', to: 'e2', illicit: true }, { from: 'n2', to: 'n1', illicit: false }],
  [{ from: 'm', to: 'e2', illicit: true }, { from: 'n4', to: 'n3', illicit: false }],
  [{ from: 'n1', to: 'n2', illicit: false }, { from: 'n4', to: 'm', illicit: false }],
]
const ONSET = 2
const FIRST_OUTFLOW = 4
// Rank of the mule among all accounts at each day's end, per scenario (illustrative)
const RANKS = { early: [18204, 61, 4, 2, 9, 4120], late: [18204, 214, 58, 3, 11, 3980] }
const ALERT_DAY = { early: 3, late: 4 }
const STEP_MS = 2600

type Scenario = keyof typeof RANKS

export function MuleFlow() {
  const reduce = useReducedMotion()
  const [scenario, setScenario] = useState<Scenario>('early')
  const [day, setDay] = useState(1)
  const [playing, setPlaying] = useState(!reduce)

  // 1. Advance one day per step while playing; loop back to day 1 after the last day
  useEffect(() => {
    if (!playing) return
    const t = setTimeout(() => setDay((d) => (d % DAYS.length) + 1), STEP_MS)
    return () => clearTimeout(t)
  }, [playing, day])

  const alertDay = ALERT_DAY[scenario]
  const alerted = day >= alertDay
  const early = alertDay < FIRST_OUTFLOW
  const muleActive = day >= ONSET
  const moves = DAYS[day - 1]

  return (
    <figure className="flow panel">
      <div className="flow-head">
        <SegmentedControl value={scenario} aria-label="Scenario"
                          onArcChange={(e) => { setScenario(e.detail.value as Scenario); setDay(1); setPlaying(!reduce) }}>
          <Option value="early">Alert before the money moves</Option>
          <Option value="late">Alert after the money moved</Option>
        </SegmentedControl>
        <div className="flow-controls">
          <Button variant="secondary" size="sm" onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</Button>
          <Button variant="ghost" size="sm" onClick={() => { setPlaying(false); setDay((d) => (d % DAYS.length) + 1) }}>Next day</Button>
        </div>
      </div>

      <svg viewBox="0 0 960 360" className="flow-svg" role="img"
           aria-label={`Day ${day}: ${alerted ? `alert raised on day ${alertDay}` : 'no alert yet'}`}>
        {/* 2. Static links: every pair that ever transfers, drawn faint */}
        {[...new Set(DAYS.flat().map((m) => `${m.from}-${m.to}`))].map((k) => {
          const [a, b] = k.split('-').map((id) => AT[id])
          return <line key={k} x1={a.x} y1={a.y} x2={b.x} y2={b.y} className="link" />
        })}
        {/* 3. Today's transfers as moving packets; illicit money in amber */}
        {moves.map((m, i) => {
          const a = AT[m.from], b = AT[m.to]
          const held = early && alerted && m.illicit && m.from === 'm'
          return (
            <g key={`${day}-${scenario}-${i}`}>
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y}
                    className={m.illicit ? (held ? 'link held' : 'link illicit') : 'link today'} />
              {!reduce && (
                <motion.circle r={m.illicit ? 8 : 5} className={m.illicit ? (held ? 'packet held' : 'packet illicit') : 'packet'}
                               initial={{ cx: a.x, cy: a.y, opacity: 0 }}
                               animate={{ cx: held ? (a.x + b.x) / 2 : b.x, cy: held ? (a.y + b.y) / 2 : b.y, opacity: [0, 1, 1, held ? 1 : 0.2] }}
                               transition={{ duration: 1.4, delay: 0.15 * i, ease: 'easeInOut' }} />
              )}
            </g>
          )
        })}
        {/* 4. End-of-day scoring sweep */}
        {!reduce && (
          <motion.rect key={`sweep-${day}-${scenario}`} y={0} width={3} height={360} className="sweep"
                       initial={{ x: 0, opacity: 0 }} animate={{ x: 960, opacity: [0, 0.9, 0.9, 0] }}
                       transition={{ duration: 0.9, delay: 1.5, ease: 'linear' }} />
        )}
        {/* 5. Accounts; the mule turns amber at onset and gets a red ring once alerted */}
        {NODES.map((n) => (
          <g key={n.id} transform={`translate(${n.x} ${n.y})`}>
            {n.kind === 'mule' && alerted && (
              <motion.circle r={44} className="alert-ring" initial={{ scale: 0.6, opacity: 0 }}
                             animate={{ scale: 1, opacity: 1 }} transition={{ duration: 0.4 }} />
            )}
            <circle r={n.kind === 'mule' ? 30 : n.kind === 'normal' ? 9 : 16}
                    className={`node ${n.kind}${n.kind === 'mule' && muleActive ? ' active' : ''}`} />
            {n.label && <text y={n.kind === 'mule' ? 56 : 34} className="node-label">{n.label}</text>}
          </g>
        ))}
        {alerted && (
          <g transform={`translate(${AT.m.x + 52} ${AT.m.y - 52})`}>
            <rect width={176} height={30} rx={4} className={early ? 'badge early' : 'badge late'} />
            <text x={10} y={20} className="badge-text">Alert on day {alertDay}{early ? ' · in time' : ' · too late'}</text>
          </g>
        )}
      </svg>

      {/* 6. Day strip: the mule's rank at each day's end; the alert window runs from onset to the day before the first outflow */}
      <ol className="day-strip">
        {RANKS[scenario].map((r, i) => {
          const d = i + 1
          const window = d >= ONSET && d < FIRST_OUTFLOW
          return (
            <li key={d} className={[d === day ? 'now' : '', window ? 'window' : '', d === alertDay ? 'alert' : '',
                                    d === FIRST_OUTFLOW ? 'outflow' : ''].join(' ')}
                onClick={() => { setPlaying(false); setDay(d) }}>
              <span className="d">Day {d}</span>
              <span className="r">rank {r.toLocaleString('en-US')}</span>
              <span className="note">{d === ONSET ? 'first illicit inflow' : d === FIRST_OUTFLOW ? 'first illicit outflow' : d === alertDay ? 'in top 10: alert' : ''}</span>
            </li>
          )
        })}
      </ol>
      <figcaption>
        Illustrative account. Every account is scored at the end of each day; the 10 highest new scores become alerts.
        An alert counts as early only if it comes before the day of the first illicit outflow (shaded days).
      </figcaption>
    </figure>
  )
}
