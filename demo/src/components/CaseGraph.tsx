// One laundering case as a graph, replayed day by day: transfers appear in order, mules turn orange when dirty money arrives
import { useEffect, useMemo, useState } from 'react'
import { useReducedMotion } from 'motion/react'
import { Button } from '@arclux/arc-ui-react/Button'
import type { ExampleCase, Role } from '../data'
import type { Glyph } from '../icons'
import { curve, onCurve } from '../curves'
import { FlowCard, FlowRecord } from './flow'

const W = 960
const H = 388
const CARD = { w: 122, h: 46 }
const STEP_MS = 1300
const EMPTY_MS = 350 // days without a transfer pass quickly
const ROLE_LABEL: Record<Role, string> = {
  source: 'Source', relay: 'Mule', destination: 'Exit', collector: 'Collector', disperser: 'Disperser', pass_through: 'Middle',
}
const ROLE_ICON: Record<Role, Glyph> = {
  source: 'landmark', relay: 'person', destination: 'logOut', collector: 'person', disperser: 'person', pass_through: 'person',
}
type Point = { x: number; y: number } // middle of a card
type Line = { d: string; label: [number, number]; ends: [number, number][] }

// Ring for a cycle (every account sends and receives); columns by distance from the sources otherwise
function layout(c: ExampleCase): Map<number, Point> {
  const ids = c.members.map((m) => m.acct)
  const pos = new Map<number, Point>()
  if (c.typology === 'cycle') {
    // 1. Follow the money from the first transfer so neighbours on the ring are partners
    const next = new Map(c.transfers.map((t) => [t[0], t[1]]))
    const order = [c.transfers[0][0]]
    while (order.length < ids.length && next.has(order[order.length - 1])) {
      const n = next.get(order[order.length - 1])!
      if (order.includes(n)) break
      order.push(n)
    }
    ids.filter((i) => !order.includes(i)).forEach((i) => order.push(i))
    order.forEach((id, i) => {
      const a = (2 * Math.PI * i) / order.length - Math.PI / 2
      pos.set(id, { x: W / 2 + 340 * Math.cos(a), y: H / 2 + 158 * Math.sin(a) })
    })
    return pos
  }
  // 2. Column = longest path from a source; one pass per account settles it, the cap guards against loops
  const layer = new Map(ids.map((i) => [i, 0]))
  ids.forEach(() => c.transfers.forEach(([a, b]) => layer.set(b, Math.min(ids.length, Math.max(layer.get(b)!, layer.get(a)! + 1)))))
  const used = [...new Set(layer.values())].sort((a, b) => a - b)
  used.forEach((l, k) => {
    // Order a column by the height of its senders, so lines cross less
    const height = (id: number) => {
      const ys = c.transfers.filter((t) => t[1] === id && pos.has(t[0])).map((t) => pos.get(t[0])!.y)
      return ys.length ? ys.reduce((m, n) => m + n, 0) / ys.length : 0
    }
    const column = ids.filter((i) => layer.get(i) === l).sort((a, b) => height(a) - height(b))
    column.forEach((id, j) => pos.set(id, {
      x: used.length > 1 ? 66 + ((W - 132) * k) / (used.length - 1) : W / 2,
      y: (H * (j + 0.5)) / column.length,
    }))
  })
  return pos
}

// One line per transfer, from card edge to card edge, with a free spot for its label
function lines(c: ExampleCase, pos: Map<number, Point>): Line[] {
  return c.transfers.map(([a, b]) => {
    const p = pos.get(a)!, q = pos.get(b)!
    if (c.typology === 'cycle') {
      // 1. Ring: straight between the cards, label towards the centre
      const dx = q.x - p.x, dy = q.y - p.y
      const cut = Math.min((CARD.w / 2 + 5) / Math.abs(dx || 1e-9), (CARD.h / 2 + 5) / Math.abs(dy || 1e-9))
      const [x1, y1, x2, y2] = [p.x + dx * cut, p.y + dy * cut, q.x - dx * cut, q.y - dy * cut]
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2
      return { d: `M${x1},${y1}L${x2},${y2}`, label: [mx + (W / 2 - mx) * 0.2, my + (H / 2 - my) * 0.22 + 4], ends: [] }
    }
    // 2. Columns: lines that share a card are spread over its side; the label sits where they are furthest apart
    const spread = (id: number, side: 0 | 1, other: Point) => {
      const others = c.transfers.filter((t) => t[side] === id).map((t) => pos.get(t[1 - side])!.y).sort((m, n) => m - n)
      return { n: others.length, off: (others.indexOf(other.y) - (others.length - 1) / 2) * Math.min(10, 34 / others.length) }
    }
    const out = spread(a, 0, q), into = spread(b, 1, p)
    const ends: [[number, number], [number, number]] = [[p.x + CARD.w / 2, p.y + out.off], [q.x - CARD.w / 2, q.y + into.off]]
    // Next to the card with a single line, on the side the line bends away from
    const [near, far, t] = out.n > into.n ? [q, p, 0.84] : into.n > out.n ? [p, q, 0.16] : [p, q, 0.5]
    const [x, y] = onCurve(...ends[0], ...ends[1], t)
    const gap = ends[1][0] - ends[0][0]
    const shift = t === 0.5 ? 0 : Math.max(0, 46 - (t < 0.5 ? x - ends[0][0] : gap - (x - ends[0][0]))) * (t < 0.5 ? 1 : -1)
    return { d: curve(...ends[0], ...ends[1]), label: [x + shift, near.y > far.y + 1 ? y + 17 : y - 9], ends }
  })
}

export function CaseGraph({ data }: { data: ExampleCase }) {
  const first = data.transfers[0][2]
  const last = data.transfers[data.transfers.length - 1][2]
  const reduce = useReducedMotion()
  // A chosen case plays once from its first day
  const [day, setDay] = useState(reduce ? last : first)
  const [playing, setPlaying] = useState(!reduce)
  const pos = useMemo(() => layout(data), [data])
  const paths = useMemo(() => lines(data, pos), [data, pos])
  const ring = data.typology === 'cycle'
  const legit = data.typology === 'pass_through'
  const busy = data.transfers.some((t) => t[2] === day)

  // One day per step while playing; stops on the last day
  useEffect(() => {
    if (!playing) return
    const t = setTimeout(() => (day >= last ? setPlaying(false) : setDay(day + 1)), busy ? STEP_MS : EMPTY_MS)
    return () => clearTimeout(t)
  }, [playing, day, last, busy])
  const play = () => { if (!playing && day >= last) setDay(first); setPlaying(!playing) }

  const received = new Set(data.transfers.filter((t) => t[2] <= day).map((t) => t[1]))
  return (
    <figure className="case">
      <div className="dia-scroll">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" className={legit ? 'legit' : ''}
             aria-label={`Transfers of case ${data.alert} up to day ${day}`}>
          <defs>
            <marker id="tip-now" viewBox="0 0 8 8" refX="7" refY="4" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto"><path d="M0,0L8,4L0,8z" fill="context-stroke" /></marker>
          </defs>
          {/* 1. Lines: faint until the money moves, strong on the day itself */}
          {data.transfers.map((t, i) => (
            <path key={i} d={paths[i].d} markerEnd={ring ? 'url(#tip-now)' : undefined}
                  className={['dia-edge', t[2] <= day ? 'mule' : 'later', t[2] === day ? 'near' : ''].join(' ')} />
          ))}
          {data.transfers.map((t, i) => t[2] === day && <FlowRecord key={`${day}-${i}`} d={paths[i].d} kind="mule" duration={1} />)}
          {/* 2. Accounts */}
          {data.members.map((m) => {
            const p = pos.get(m.acct)!
            const hot = (m.mule || m.role === 'pass_through') && received.has(m.acct)
            return (
              <g key={m.acct} className={['flow-card', m.mule || m.role === 'pass_through' ? 'through' : '', hot ? 'hot' : ''].join(' ')}>
                <FlowCard x={p.x - CARD.w / 2} y={p.y - CARD.h / 2} {...CARD} label={m.mule ? 'Mule' : ROLE_LABEL[m.role]} sub={String(m.acct)} icon={ROLE_ICON[m.role]} mono />
              </g>
            )
          })}
          {paths.flatMap((l, i) => l.ends.map(([x, y], j) => <circle key={`${i}-${j}`} className={data.transfers[i][2] <= day ? 'dia-port mule' : 'dia-port'} cx={x} cy={y} r={3} />))}
          {/* 3. Day and amount of the transfers so far */}
          {data.transfers.map(([, , d, amount], i) => d <= day && (
            <text key={i} className={d === day ? 'flow-amount now' : 'flow-amount'} x={paths[i].label[0]} y={paths[i].label[1]}>{`d${d} · ${Math.round(amount).toLocaleString('en-US')}`}</text>
          ))}
        </svg>
      </div>
      <div className="case-controls">
        <Button size="sm" variant="secondary" onClick={play}>{playing ? 'Pause' : 'Play'}</Button>
        <input type="range" min={first} max={last} value={day} aria-label="Day"
               onChange={(e) => { setPlaying(false); setDay(Number(e.target.value)) }} />
        <span className="case-day">Day {day}</span>
      </div>
    </figure>
  )
}
