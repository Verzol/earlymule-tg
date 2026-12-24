// Shared parts of every money-flow picture: account cards and records that travel along a path
import { useEffect, useRef } from 'react'
import { animate, useReducedMotion } from 'motion/react'
import { GLYPHS, type Glyph } from '../icons'

export type FlowKind = 'raw' | 'mule' | 'score'

type CardProps = { x: number; y: number; w: number; h: number; label: string; sub?: string; icon?: Glyph; mono?: boolean }

/** White card with an icon, a name and a second line; the parent group sets the tone. */
export function FlowCard({ x, y, w, h, label, sub, icon, mono }: CardProps) {
  const middle = y + h / 2
  return (
    <>
      <rect className="dia-card" x={x} y={y} width={w} height={h} rx={12} />
      {icon && <svg className="dia-icon" x={x + 12} y={middle - 9} width={18} height={18} aria-hidden="true" dangerouslySetInnerHTML={{ __html: GLYPHS[icon] }} />}
      <text className="dia-label" x={x + 39} y={middle + (sub ? -3 : 5)}>{label}</text>
      {sub && <text className={mono ? 'dia-sub mono' : 'dia-sub'} x={x + 39} y={middle + 15}>{sub}</text>}
    </>
  )
}

type RecordProps = { d: string; kind: FlowKind; delay?: number; duration?: number; reverse?: boolean; to?: number }

/** One record that travels once along path `d`; `to` below 1 makes it stop on the way and stay there. */
export function FlowRecord({ d, kind, delay = 0, duration = 1, reverse = false, to = 1 }: RecordProps) {
  const group = useRef<SVGGElement>(null)
  const reduce = useReducedMotion()
  useEffect(() => {
    const g = group.current
    if (!g) return
    const [trail, dot] = [...g.children] as [SVGPathElement, SVGElement]
    const length = trail.getTotalLength()
    const tail = Math.min(46, length / 2)
    // Written to the SVG directly, so React does not render on every frame
    const run = animate(0, to, {
      delay, duration, ease: 'easeInOut',
      onUpdate: (p) => {
        const pos = (reverse ? 1 - p : p) * length
        const { x, y } = trail.getPointAtLength(pos)
        g.setAttribute('opacity', String(Math.min(1, p * 12, to < 1 ? 1 : (1 - p) * 12)))
        dot.setAttribute('transform', `translate(${x} ${y})`)
        trail.setAttribute('stroke-dasharray', `${tail} ${length + tail}`)
        trail.setAttribute('stroke-dashoffset', String(reverse ? -pos : tail - pos))
      },
    })
    return () => run.stop()
  }, [d, delay, duration, reverse, to, reduce])
  if (reduce) return null
  return (
    <g ref={group} className={`dia-record ${kind}`} opacity={0}>
      <path d={d} />
      {kind === 'score' ? <rect x={-4.5} y={-4.5} width={9} height={9} rx={2} /> : <circle r={4.2} />}
    </g>
  )
}
