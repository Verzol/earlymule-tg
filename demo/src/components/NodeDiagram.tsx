// Animated, clickable data flow: records travel between cards and become scores inside the core; the chosen card opens its explanation
import { useEffect, useMemo, useRef, useState } from 'react'
import { useReducedMotion } from 'motion/react'
import { IconButton } from '@arclux/arc-ui-react/IconButton'
import type { Glyph } from '../icons'
import { FlowCard, type FlowKind } from './flow'

// `core` is the square where records turn into scores; its label sits underneath
export type DiagramNode = { id: string; x: number; y: number; w?: number; h?: number; label: string; sub?: string; icon?: Glyph; core?: boolean; tone?: 'truth' | 'role' }
// 'drop' leaves from the bottom of a card; 'run' stays level below the cards in between, then rises into its target
export type DiagramEdge = [from: string, to: string, style?: { truth?: boolean; route?: 'drop' | 'run' }]

const NODE_W = 170, NODE_H = 56, CORE = 84
const STEP = 1.5 // seconds between two neighbouring columns
const PERIOD = 2 // a new record leaves every 2 columns of time
const mod = (a: number, n: number) => ((a % n) + n) % n
const smooth = (p: number) => p * p * (3 - 2 * p)

type Placed = DiagramNode & { w: number; h: number; depth: number }
type Edge = { id: string; from: string; to: string; d: string; kind: FlowKind; truth: boolean; start: number; time: number; slots: number; ends: [number, number][] }

/** Place the cards, give every card its column (longest path from the input) and draw one path per edge. */
function layout(nodes: DiagramNode[], edges: DiagramEdge[]) {
  // 1. Columns set the timing, so records that meet at a card arrive together
  const depth = new Map(nodes.map((n) => [n.id, 0]))
  for (let i = 0; i < nodes.length; i++) for (const [a, b] of edges) depth.set(b, Math.max(depth.get(b)!, depth.get(a)! + 1))
  const at = new Map<string, Placed>(nodes.map((n) => [n.id, { ...n, w: n.w ?? (n.core ? CORE : NODE_W), h: n.h ?? (n.core ? CORE : NODE_H), depth: depth.get(n.id)! }]))
  // 2. Everything after the core carries scores
  const scored = new Set(nodes.filter((n) => n.core).map((n) => n.id))
  for (let i = 0; i < nodes.length; i++) for (const [a, b, s] of edges) if (scored.has(a) && !s?.truth) scored.add(b)
  // 3. Paths: edges entering the same card are spread over its left side, highest source first
  const middle = (n: Placed) => n.y + n.h / 2
  const paths = edges.map(([a, b, style = {}]): Edge => {
    const p = at.get(a)!, q = at.get(b)!
    const above = q.x < p.x + p.w && !style.route
    const incoming = edges.filter(([, to]) => to === b).map(([from]) => at.get(from)!).sort((m, n) => middle(m) - middle(n))
    const gap = q.core ? 14 : 12
    const y2 = middle(q) + (incoming.indexOf(p) - (incoming.length - 1) / 2) * gap
    let d: string, ends: [number, number][]
    if (above) {
      const [x, y1, end] = [p.x + p.w / 2, p.y + p.h, q.y]
      d = `M${x},${y1}V${end}`
      ends = [[x, y1], [x, end]]
    } else if (style.route === 'drop') {
      const [x, y1] = [p.x + p.w / 2, p.y + p.h]
      d = `M${x},${y1}C${x},${y2} ${x + 60},${y2} ${x + 130},${y2}H${q.x}`
      ends = [[x, y1], [q.x, y2]]
    } else {
      const [x1, y1] = [p.x + p.w, middle(p)]
      const bend = style.route === 'run' ? q.x - 140 : x1
      const mid = (bend + q.x) / 2
      d = `M${x1},${y1}H${bend}C${mid},${y1} ${mid},${y2} ${q.x},${y2}`
      ends = [[x1, y1], [q.x, y2]]
    }
    const start = p.depth + (p.core ? 0.55 : 0.2)
    const time = q.depth - start
    return { id: `${a}-${b}`, from: a, to: b, d, truth: !!style.truth, start, time, slots: Math.ceil(time / PERIOD),
             kind: scored.has(a) ? 'score' : style.truth || p.tone === 'role' ? 'mule' : 'raw', ends: ends.filter((_, i) => !(i ? q : p).core) }
  })
  return { at: [...at.values()], paths }
}

/** Move the records by writing to the SVG directly, so React does not render on every frame. */
function useRecords(root: React.RefObject<SVGSVGElement | null>, flow: ReturnType<typeof layout>, moving: boolean) {
  const clock = useRef(0)
  useEffect(() => {
    const svg = root.current
    if (!svg || !moving) return
    // 1. Collect the moving parts once
    const lines = flow.paths.map((e) => {
      const line = svg.querySelector<SVGPathElement>(`[data-edge="${e.id}"]`)!
      const length = line.getTotalLength()
      const slots = [...svg.querySelectorAll<SVGGElement>(`[data-record="${e.id}"]`)].map((g) => {
        const trail = g.firstElementChild as SVGPathElement, dot = g.lastElementChild as SVGElement
        return { g, trail, dot }
      })
      return { e, line, length, tail: Math.min(46, length / 2), slots }
    })
    const cores = flow.at.filter((n) => n.core).map((n) => {
      const g = svg.querySelector<SVGGElement>(`[data-core="${n.id}"]`)!
      const [ring, dot, square] = [...g.children] as SVGElement[]
      return { n, ring, dot, square }
    })
    // 2. One frame: every position follows from the clock alone
    const draw = (t: number) => {
      for (const { e, line, length, tail, slots } of lines) {
        slots.forEach(({ g, trail, dot }, i) => {
          const p = mod(t - e.start - i * PERIOD, e.slots * PERIOD) / e.time
          if (p >= 1) { g.setAttribute('opacity', '0'); return }
          const pos = smooth(p) * length
          const { x, y } = line.getPointAtLength(pos)
          g.setAttribute('opacity', String(Math.min(1, p * 12, (1 - p) * 12)))
          dot.setAttribute('transform', `translate(${x} ${y})`)
          trail.setAttribute('stroke-dasharray', `${tail} ${length + tail}`)
          trail.setAttribute('stroke-dashoffset', String(tail - pos))
        })
      }
      // Inside the core: a record enters on the left, turns into a score in the middle and leaves on the right
      for (const { n, ring, dot, square } of cores) {
        const p = mod(t - n.depth, PERIOD) / 0.55
        const x = (Math.min(1, p) - 0.5) * (n.w - 14)
        ring.setAttribute('transform', `rotate(${(t * 40) % 360})`)
        dot.setAttribute('transform', `translate(${x} 0)`)
        square.setAttribute('transform', `translate(${x} 0)`)
        dot.setAttribute('opacity', p < 0.5 ? '1' : '0')
        square.setAttribute('opacity', p >= 0.5 && p < 1 ? '1' : '0')
      }
    }
    // 3. Run only while the diagram is on screen (hidden tabs stop animation frames by themselves)
    let frame = 0, last = 0
    const tick = (now: number) => {
      if (last) clock.current += Math.min(now - last, 60) / 1000 / STEP
      last = now
      draw(clock.current)
      frame = requestAnimationFrame(tick)
    }
    const seen = new IntersectionObserver(([entry]) => {
      cancelAnimationFrame(frame)
      last = 0
      if (entry.isIntersecting) frame = requestAnimationFrame(tick)
    })
    seen.observe(svg)
    return () => { seen.disconnect(); cancelAnimationFrame(frame) }
  }, [root, flow, moving])
}

type Props = {
  nodes: DiagramNode[]; edges: DiagramEdge[]; width: number; height: number; label: string
  selected: string; onSelect: (id: string) => void
}

export function NodeDiagram({ nodes, edges, width, height, label, selected, onSelect }: Props) {
  const reduce = useReducedMotion()
  const [playing, setPlaying] = useState(true)
  const [hovered, setHovered] = useState<string | null>(null)
  const svg = useRef<SVGSVGElement>(null)
  const flow = useMemo(() => layout(nodes, edges), [nodes, edges])
  useRecords(svg, flow, playing && !reduce)
  const focus = hovered ?? selected
  const near = (e: Edge) => (e.from === focus || e.to === focus ? 'near' : '')

  return (
    <div className="diagram">
      {!reduce && <IconButton className="dia-pause" name={playing ? 'pause' : 'play'} size="sm" variant="ghost"
                              label={playing ? 'Pause the animation' : 'Play the animation'} onClick={() => setPlaying(!playing)} />}
      <div className="dia-scroll">
        <svg ref={svg} viewBox={`0 0 ${width} ${height}`} role="group" aria-label={label}>
          {flow.paths.map((e) => <path key={e.id} data-edge={e.id} className={`dia-edge ${e.kind} ${e.truth ? 'truth' : ''} ${near(e)}`} d={e.d} />)}
          {!reduce && flow.paths.map((e) => Array.from({ length: e.slots }, (_, i) => (
            <g key={`${e.id}-${i}`} data-record={e.id} className={`dia-record ${e.kind}`} opacity={0}>
              <path d={e.d} />
              {e.kind === 'score' ? <rect x={-4.5} y={-4.5} width={9} height={9} rx={2} /> : <circle r={4.2} />}
            </g>
          )))}
          {flow.at.map((n) => (
            <g key={n.id} className={['dia-node', n.tone ?? '', n.core ? 'core' : '', selected === n.id ? 'on' : ''].join(' ')} role="button" tabIndex={0}
               aria-pressed={selected === n.id} aria-label={n.sub ? `${n.label}: ${n.sub}` : n.label} onClick={() => onSelect(n.id)}
               onPointerEnter={(ev) => { if (ev.pointerType === 'mouse') setHovered(n.id) }} onPointerLeave={() => setHovered(null)}
               onKeyDown={(ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); onSelect(n.id) } }}>
              {n.core ? (
                <>
                  <rect className="dia-card" x={n.x} y={n.y} width={n.w} height={n.h} rx={20} />
                  <g transform={`translate(${n.x + n.w / 2} ${n.y + n.h / 2})`} data-core={n.id}>
                    <circle className="dia-ring" r={23} />
                    <circle className="dia-in" r={4.2} opacity={0} />
                    <rect className="dia-out" x={-4.5} y={-4.5} width={9} height={9} rx={2} />
                  </g>
                  <text className="dia-label mid" x={n.x + n.w / 2} y={n.y + n.h + 21}>{n.label}</text>
                  {n.sub && <text className="dia-sub mid" x={n.x + n.w / 2} y={n.y + n.h + 38}>{n.sub}</text>}
                </>
              ) : <FlowCard x={n.x} y={n.y} w={n.w} h={n.h} label={n.label} sub={n.sub} icon={n.icon} />}
            </g>
          ))}
          {flow.paths.flatMap((e) => e.ends.map(([x, y], i) => <circle key={`${e.id}-${i}`} className={`dia-port ${e.kind} ${near(e)}`} cx={x} cy={y} r={3} />))}
        </svg>
      </div>
    </div>
  )
}
