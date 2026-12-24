// Figure of the Methodology page: one real mule followed through every step, from the scoring day to the verdict
import type { MethodExample } from '../data'
import { FlowRecord } from './flow'

const W = 760
const H = 320
const L = 24
const R = W - 24
const BASE = 150 // zero line of the transfer bars
const HEIGHTS = [265, 345, 320, H, 370, 370, H] // drawing height per step, so no step leaves an empty band
const LANES = { emtg: 292, lgbm: 340 }
const STAR = 'M0,-10L2.9,-3.4L10,-3.1L4.4,1.4L6.2,8.4L0,4.4L-6.2,8.4L-4.4,1.4L-10,-3.1L-2.9,-3.4Z'
const REST = 29 // days after an alert on which the account is skipped

export function MethodFigure({ step, data }: { step: number; data: MethodExample }) {
  if (step === 3) return <SplitScene day={data.day} />
  if (step === 6) return <CompareScene />
  const x = (d: number) => L + ((R - L) * (d - data.first + 0.5)) / (data.last - data.first + 1)
  const edge = (d: number) => x(d) + (x(1) - x(0)) / 2 // end of day d
  const height = (amount: number) => Math.max(5, amount * 0.085)
  const day = data.day
  const cut = step <= 1
  // Transfers of one day and direction are stacked away from the zero line
  const seen = new Map<string, number>()
  return (
    <svg viewBox={`0 0 ${W} ${HEIGHTS[step]}`} role="img" aria-label={`Account ${data.acct}, step ${step + 1}`}>
      <defs>
        <pattern id="unread" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" className="hatch" /></pattern>
      </defs>
      <text className="m-title" x={L} y={22}>Account {data.acct}: money received (up) and sent (down) per day</text>

      {/* 1. Backgrounds: unread future, label periods, the days on which an alert is in time */}
      {cut && <rect x={edge(day)} y={40} width={R - edge(day)} height={215} fill="url(#unread)" />}
      {step === 2 && (
        <>
          <rect className="z-neg" x={L} y={40} width={edge(data.onset - 1) - L} height={215} />
          <rect className="z-pos" x={edge(data.onset - 1)} y={40} width={edge(data.completion) - edge(data.onset - 1)} height={215} />
          <text className="m-label" x={(L + edge(data.onset - 1)) / 2} y={280}>negative: not a mule yet</text>
          <text className="m-label strong" x={(edge(data.onset - 1) + edge(data.completion)) / 2} y={305}>positive: days {data.onset}–{data.completion}</text>
          <text className="m-label" x={(edge(data.completion) + R) / 2} y={280}>no label, still ranked</text>
        </>
      )}
      {step === 5 && <rect className="z-ok" x={edge(data.onset - 1)} y={40} width={edge(data.first_outflow - 1) - edge(data.onset - 1)} height={325} />}

      {/* 2. Transfers */}
      <line className="base" x1={L} x2={R} y1={BASE} y2={BASE} />
      {data.transfers.map(([d, out, amount, bad], i) => {
        const key = `${d}-${out}`
        const below = seen.get(key) ?? 1
        const h = height(amount)
        seen.set(key, below + h + 2)
        const hidden = cut && d > day
        return (
          <rect key={i} className={['m-bar', bad ? 'bad' : '', hidden || (step === 1 && d <= day - 30) ? 'faint' : ''].join(' ')}
                x={x(d) - 4} width={8} rx={1.5} y={out ? BASE + below : BASE - below - h} height={h} />
        )
      })}
      {Array.from({ length: 7 }, (_, i) => data.first + i * 10).map((d) => <text key={d} className="m-tick" x={x(d)} y={250}>{d}</text>)}

      {/* 3. What the step adds */}
      {cut && (
        <>
          <line className="m-now" x1={edge(day)} x2={edge(day)} y1={40} y2={255} />
          <text className="m-label accent" x={edge(day) - 6} y={52} textAnchor="end">end of day {day}</text>
          <text className="m-label" x={(edge(day) + R) / 2} y={66}>not known yet</text>
        </>
      )}
      {step === 1 && [[1, 276], [7, 304], [30, 332]].map(([w, y]) => (
        <g key={w}>
          <path className="bracket" d={`M${edge(day - w)},${y - 6}V${y}H${edge(day)}V${y - 6}`} />
          <text className="m-label" x={edge(day) + 10} y={y + 3} textAnchor="start">{w === 1 ? 'last day' : `last ${w} days`}</text>
        </g>
      ))}
      {step >= 4 && (['emtg', 'lgbm'] as const).map((m) => {
        const y = LANES[m]
        return (
          <g key={m} className={`lane ${m}`}>
            <text className="m-label" x={L} y={y - 14} textAnchor="start">{m === 'emtg' ? 'EarlyMule-TG' : 'LightGBM'}</text>
            <line className="base" x1={L} x2={R} y1={y} y2={y} />
            {data.alerts[m].map((d) => (
              <g key={d}>
                <rect className="rest" x={edge(d)} y={y - 6} width={Math.min(edge(d + REST), R) - edge(d)} height={12} rx={3} />
                <path className="m-star" d={STAR} transform={`translate(${x(d)},${y})`} />
                {(step === 4 || d < 680) && <text className="m-tick" x={x(d)} y={y + 24}>{step === 4 ? `day ${d}, rank ${data.ranks[m][d]}` : d < data.onset ? 'too early' : 'in time'}</text>}
              </g>
            ))}
            {step === 4 && <text className="m-tick rest-text" x={edge(data.alerts[m][0] + 15)} y={y - 11}>30-day rest</text>}
          </g>
        )
      })}
      {step === 5 && (
        <>
          <line className="m-out" x1={x(data.first_outflow)} x2={x(data.first_outflow)} y1={40} y2={365} />
          <text className="m-label" x={x(data.first_outflow) + 6} y={52} textAnchor="start">dirty money leaves, day {data.first_outflow}</text>
          <text className="m-label ok" x={edge(data.onset - 1) - 6} y={52} textAnchor="end">alert here counts</text>
        </>
      )}
    </svg>
  )
}

// The 720 simulated days cut into training, validation and test
function SplitScene({ day }: { day: number }) {
  const x = (d: number) => L + ((R - L) * d) / 720
  const parts = [
    { from: 0, to: 432, name: 'Train', text: 'days 0–431, fits the models', cls: 'train' },
    { from: 432, to: 540, name: 'Validation', text: 'days 432–539', cls: 'val' },
    { from: 540, to: 720, name: 'Test', text: 'days 540–719', cls: 'test' },
  ]
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Split of the simulated days">
      <text className="m-title" x={L} y={22}>720 simulated days, split by time</text>
      {parts.map((p) => (
        <g key={p.name} className={`split ${p.cls}`}>
          <rect x={x(p.from) + 1} y={130} width={x(p.to) - x(p.from) - 2} height={64} rx={4} />
          <text className="split-name" x={(x(p.from) + x(p.to)) / 2} y={167}>{p.name}</text>
          <text className="m-label" x={(x(p.from) + x(p.to)) / 2} y={216}>{p.text}</text>
        </g>
      ))}
      <line className="m-dash" x1={x(30)} x2={x(30)} y1={116} y2={194} />
      <text className="m-label" x={x(30) + 6} y={112} textAnchor="start">day 30: the 30-day window is full, training rows start</text>
      <text className="m-label" x={(x(432) + x(540)) / 2} y={250}>chooses features,</text>
      <text className="m-label" x={(x(432) + x(540)) / 2} y={267}>settings and when to stop</text>
      <text className="m-label" x={(x(540) + x(720)) / 2} y={250}>final numbers only</text>
      <path className="m-star solo" d={STAR} transform={`translate(${x(day)},100)`} />
      <text className="m-label strong" x={x(day)} y={82}>our account, day {day}</text>
    </svg>
  )
}

// Where a claim is formed, and where it is tested
function CompareScene() {
  const boxes = [
    { x: 24, title: 'Main bank', lines: ['choose models', 'and settings'], cls: '' },
    { x: 274, title: '3 new banks', lines: ['first round,', '491 test mules'], cls: 'on' },
    { x: 524, title: '5 more banks', lines: ['second round,', 'same rules'], cls: 'on' },
  ]
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Where models are chosen and where they are compared">
      <text className="m-title" x={L} y={22}>Claims are tested on banks that played no part in choosing the model</text>
      {boxes.map((b, i) => (
        <g key={b.title} className={`cmp ${b.cls}`}>
          <rect x={b.x} y={110} width={212} height={120} rx={14} />
          <text className="split-name" x={b.x + 106} y={148}>{b.title}</text>
          {b.lines.map((l, j) => <text key={l} className="m-label" x={b.x + 106} y={176 + j * 19}>{l}</text>)}
          {i > 0 && (
            <>
              <path className="dia-edge score near" d={`M${b.x - 38},170H${b.x}`} />
              <FlowRecord d={`M${b.x - 38},170H${b.x}`} kind="score" delay={0.4 + i * 0.7} duration={0.7} />
              {[b.x - 38, b.x].map((x) => <circle key={x} className="dia-port score near" cx={x} cy={170} r={3} />)}
            </>
          )}
        </g>
      ))}
      <line className="m-dash" x1={255} x2={255} y1={80} y2={262} />
      <text className="m-label strong" x={255} y={70}>comparisons written down before scoring</text>
      <text className="m-label" x={W / 2} y={300}>3 training runs per model · whole laundering cases resampled for the intervals</text>
    </svg>
  )
}
