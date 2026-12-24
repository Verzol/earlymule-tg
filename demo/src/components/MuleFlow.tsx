// Animated life of one illustrative mule: money in, end-of-day scoring, alert, money out; early vs late alert
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import { Button } from '@arclux/arc-ui-react/Button'
import { SegmentedControl } from '@arclux/arc-ui-react/SegmentedControl'
import { Option } from '@arclux/arc-ui-react/Option'
import { GLYPHS, type Glyph } from '../icons'
import { curve } from '../curves'
import { FlowCard, FlowRecord } from './flow'

type Move = { from: string; to: string; illicit: boolean }

const W = 960, H = 336
const CORE = { x: 438, y: 104, size: 84 }
const CARDS: { id: string; x: number; y: number; w: number; h: number; label: string; icon: Glyph }[] = [
  { id: 's1', x: 10, y: 48, w: 130, h: 48, label: 'Source', icon: 'landmark' },
  { id: 's2', x: 10, y: 122, w: 130, h: 48, label: 'Source', icon: 'landmark' },
  { id: 's3', x: 10, y: 196, w: 130, h: 48, label: 'Source', icon: 'landmark' },
  { id: 'e1', x: 820, y: 84, w: 130, h: 48, label: 'Exit', icon: 'logOut' },
  { id: 'e2', x: 820, y: 160, w: 130, h: 48, label: 'Exit', icon: 'logOut' },
  { id: 'n1', x: 240, y: 4, w: 130, h: 40, label: 'Customer', icon: 'person' },
  { id: 'n2', x: 590, y: 4, w: 130, h: 40, label: 'Customer', icon: 'person' },
  { id: 'n3', x: 240, y: 290, w: 130, h: 40, label: 'Customer', icon: 'person' },
  { id: 'n4', x: 590, y: 290, w: 130, h: 40, label: 'Customer', icon: 'person' },
]
// Every pair that ever transfers, drawn left to right; the last two numbers move the end on the mule off its middle
const LINKS = ([['s1', 'm', 0, -14], ['s2', 'm', 0, 0], ['s3', 'm', 0, 14], ['n3', 'm', 0, 28], ['m', 'e1', -7, 0], ['m', 'e2', 7, 0],
                ['m', 'n4', 28, 0], ['n1', 'n2', 0, 0], ['n3', 'n4', 0, 0]] as [string, string, number, number][]).map(([a, b, da, db]) => {
  const box = (id: string) => (id === 'm' ? { x: CORE.x, y: CORE.y, w: CORE.size, h: CORE.size } : CARDS.find((c) => c.id === id)!)
  const p = box(a), q = box(b)
  const ends = [[p.x + p.w, p.y + p.h / 2 + da], [q.x, q.y + q.h / 2 + db]] as const
  return { a, b, ends, d: curve(...ends[0], ...ends[1]) }
})
const linkOf = (m: Move) => LINKS.find((l) => (l.a === m.from && l.b === m.to) || (l.a === m.to && l.b === m.from))!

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
  const held = (m: Move) => early && alerted && m.illicit && m.from === 'm'
  const moves = DAYS[day - 1]

  return (
    <figure className="flow">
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

      <svg viewBox={`0 0 ${W} ${H}`} className="flow-svg" role="img"
           aria-label={`Day ${day}: ${alerted ? `alert raised on day ${alertDay}` : 'no alert yet'}`}>
        {/* 2. Every pair that ever transfers; the links of today stand out, held money in dashes */}
        {LINKS.map((l) => {
          const move = moves.find((m) => linkOf(m) === l)
          return <path key={l.d} className={['dia-edge', move?.illicit ? 'mule' : '', move ? 'near' : '', move && held(move) ? 'held' : ''].join(' ')} d={l.d} />
        })}
        {/* 3. Today's transfers; an alert in time stops the dirty money on its way out */}
        {moves.map((m, i) => {
          const l = linkOf(m)
          return <FlowRecord key={`${day}-${scenario}-${i}`} d={l.d} kind={m.illicit ? 'mule' : 'raw'} reverse={l.a !== m.from}
                             delay={0.15 * i} duration={1.4} to={held(m) ? 0.4 : 1} />
        })}
        {/* 4. End-of-day scoring sweep */}
        {!reduce && (
          <motion.rect key={`sweep-${day}-${scenario}`} y={0} width={2} height={H} className="sweep"
                       initial={{ x: 0, opacity: 0 }} animate={{ x: W, opacity: [0, 0.7, 0.7, 0] }}
                       transition={{ duration: 0.9, delay: 1.6, ease: 'linear' }} />
        )}
        {/* 5. Accounts; the mule turns orange when dirty money arrives and red once alerted */}
        {CARDS.map(({ id, ...card }) => <g key={id} className="flow-card"><FlowCard {...card} /></g>)}
        <g className={['flow-core', day >= ONSET ? 'active' : '', alerted ? 'alerted' : ''].join(' ')}>
          <rect className="dia-card" x={CORE.x} y={CORE.y} width={CORE.size} height={CORE.size} rx={20} />
          <circle className="dia-ring" cx={CORE.x + CORE.size / 2} cy={CORE.y + CORE.size / 2} r={25} />
          <svg className="dia-icon" x={CORE.x + 31} y={CORE.y + 31} width={22} height={22} aria-hidden="true" dangerouslySetInnerHTML={{ __html: GLYPHS.person }} />
          <text className="dia-label mid" x={CORE.x + CORE.size / 2} y={CORE.y + CORE.size + 21}>Mule</text>
        </g>
        {LINKS.flatMap((l) => l.ends.map(([x, y], i) => ((i ? l.b : l.a) === 'm' ? null : <circle key={`${l.d}-${i}`} className="dia-port" cx={x} cy={y} r={3} />)))}
        {alerted && (
          <motion.g key={scenario} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}>
            <rect x={390} y={64} width={180} height={28} rx={8} className={early ? 'badge early' : 'badge late'} />
            <text x={480} y={83} className="badge-text">Alert on day {alertDay}, {early ? 'in time' : 'too late'}</text>
          </motion.g>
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
