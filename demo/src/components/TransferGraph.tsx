// Transfers around one account up to the replay day: senders on the left, receivers on the right, their partners outside
import { useMemo } from 'react'
import type { Edge } from '../data'
import { GLYPHS } from '../icons'
import { curve } from '../curves'
import { FlowRecord } from './flow'

const W = 1000
const H = 380
const PER_COLUMN = 13 // direct partners per column before a second column starts
const CORE = 60 // side of the square of the followed account
const MAX_FAR = 60 // more second-step accounts than this are not drawn
type Node = { id: number; x: number; y: number; near: boolean }
type Link = { from: number; to: number; count: number; amount: number; last: number; illicit: boolean }

// Fixed places for every account of the window, so nothing moves during the replay
function layout(focus: number, edges: Edge[]): { nodes: Map<number, Node>; hidden: number } {
  const nodes = new Map<number, Node>([[focus, { id: focus, x: W / 2, y: H / 2, near: true }]])
  // 1. Direct partners in order of their first transfer; one that both pays and receives stays where it came first
  const side = new Map<number, -1 | 1>()
  edges.forEach(([a, b]) => {
    if (b === focus && !side.has(a)) side.set(a, -1)
    if (a === focus && !side.has(b)) side.set(b, 1)
  })
  // 2. Accounts one step further take the side of the partner they deal with
  const far = new Map<number, number>()
  edges.forEach(([a, b]) => {
    if (side.has(a) && !side.has(b) && b !== focus && !far.has(b)) far.set(b, a)
    if (side.has(b) && !side.has(a) && a !== focus && !far.has(a)) far.set(a, b)
  })
  const drawFar = far.size <= MAX_FAR
  for (const s of [-1, 1] as const) {
    const near = [...side].filter(([, v]) => v === s).map(([id]) => id)
    const columns = Math.ceil(near.length / PER_COLUMN)
    near.forEach((id, i) => {
      const c = i % columns
      const inColumn = Math.ceil((near.length - c) / columns)
      nodes.set(id, { id, near: true, x: W / 2 + s * (200 + c * 48), y: (H * (Math.floor(i / columns) + 1)) / (inColumn + 1) })
    })
    if (!drawFar) continue
    // 3. Outer column ordered by the partner's height, so lines cross less; staggered to leave room
    const outer = [...far].filter(([, p]) => side.get(p) === s).sort((a, b) => nodes.get(a[1])!.y - nodes.get(b[1])!.y)
    outer.forEach(([id], i) => nodes.set(id, { id, near: false, x: W / 2 + s * (400 + (i % 2) * 45), y: (H * (i + 1)) / (outer.length + 1) }))
  }
  return { nodes, hidden: drawFar ? 0 : far.size }
}

type Props = { focus: number; edges: Edge[]; day: number; reveal: boolean }

export function TransferGraph({ focus, edges, day, reveal }: Props) {
  const { nodes, hidden } = useMemo(() => layout(focus, edges), [focus, edges])
  // One line per pair and direction, with what has happened up to the replay day
  const links = new Map<string, Link>()
  for (const [from, to, d, amount, illicit] of edges) {
    if (d > day || !nodes.has(from) || !nodes.has(to)) continue
    const key = `${from}-${to}`
    const l = links.get(key) ?? { from, to, count: 0, amount: 0, last: d, illicit: false }
    links.set(key, { ...l, count: l.count + 1, amount: l.amount + amount, last: d, illicit: l.illicit || illicit === 1 })
  }
  const seen = new Set([focus, ...[...links.values()].flatMap((l) => [l.from, l.to])])
  const dirty = new Set([...links.values()].filter((l) => l.illicit).flatMap((l) => [l.from, l.to]))
  const labelled = [...nodes.values()].filter((n) => n.near).length <= 2 * PER_COLUMN
  // Lines of the followed account are spread over the sides of its square, in the order of the partners' height
  const port = (l: Link): number => {
    const partner = (k: Link) => nodes.get(k.from === focus ? k.to : k.from)!
    const left = partner(l).x < W / 2
    const same = [...links.values()].filter((k) => (k.from === focus || k.to === focus) && partner(k).x < W / 2 === left)
      .sort((a, b) => partner(a).y - partner(b).y)
    return (same.indexOf(l) - (same.length - 1) / 2) * Math.min(8, (CORE - 16) / same.length)
  }
  const path = (l: Link): string => {
    const p = nodes.get(l.from)!, q = nodes.get(l.to)!
    const column = Math.abs(q.x - p.x) < 60
    const bow = p.x < W / 2 ? -1 : 1
    const end = (n: Node, toRight: boolean, gap: number): [number, number] => {
      const reach = (n.id === focus ? CORE / 2 : n.near ? 8 : 4.5) + gap
      return [n.x + (toRight ? reach : -reach), n.id === focus ? n.y + port(l) : n.y]
    }
    const right = column ? bow > 0 : q.x > p.x
    return curve(...end(p, right, 1), ...end(q, column ? right : !right, 3), bow)
  }
  // Dirty links last, so they lie on top
  const ordered = [...links.values()].sort((a, b) => Number(a.illicit) - Number(b.illicit))
  return (
    <figure className="ego">
      <div className="ego-sides"><span>Pays the account</span><span>Paid by the account</span></div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Transfers around account ${focus} up to day ${day}`}>
        <defs>
          <marker id="ego-tip" viewBox="0 0 8 8" refX="7" refY="4" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto">
            <path d="M0,0L8,4L0,8z" fill="context-stroke" />
          </marker>
        </defs>
        {ordered.map((l) => (
          <path key={`${l.from}-${l.to}`} markerEnd="url(#ego-tip)" d={path(l)}
                className={['ego-link', l.from === focus || l.to === focus ? '' : 'far', l.last === day ? 'now' : '', reveal && l.illicit ? 'illicit' : ''].join(' ')}>
            <title>{`${l.from} to ${l.to}: ${l.count} transfer${l.count > 1 ? 's' : ''}, ${l.amount.toLocaleString('en-US')} in total, last on day ${l.last}`}</title>
          </path>
        ))}
        {ordered.filter((l) => l.last === day).map((l) => (
          <FlowRecord key={`${day}-${l.from}-${l.to}`} d={path(l)} kind={reveal && l.illicit ? 'mule' : 'raw'} duration={0.6} />
        ))}
        {[...nodes.values()].filter((n) => seen.has(n.id)).map((n) => (
          <g key={n.id} className={['ego-node', n.id === focus ? 'focus' : n.near ? '' : 'far', reveal && dirty.has(n.id) ? 'illicit' : ''].join(' ')}>
            {n.id === focus ? (
              <>
                <rect className="dia-card" x={n.x - CORE / 2} y={n.y - CORE / 2} width={CORE} height={CORE} rx={16} />
                <svg className="dia-icon" x={n.x - 11} y={n.y - 11} width={22} height={22} aria-hidden="true" dangerouslySetInnerHTML={{ __html: GLYPHS.person }} />
              </>
            ) : <circle cx={n.x} cy={n.y} r={n.near ? 8 : 4.5}><title>{`Account ${n.id}`}</title></circle>}
            {(n.id === focus || (n.near && labelled)) && (
              <text x={n.x} y={n.id === focus ? n.y + CORE / 2 + 18 : n.y - 12}>{n.id}</text>
            )}
          </g>
        ))}
      </svg>
      {hidden > 0 && <p className="muted small">{hidden} accounts one step further are not drawn.</p>}
    </figure>
  )
}
