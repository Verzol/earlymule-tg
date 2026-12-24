// Replay of one account: a shared day control over its daily rank, the transfers around it and, when shown, the answer
import { useEffect, useState } from 'react'
import { Button } from '@arclux/arc-ui-react/Button'
import { RankChart, type Milestone, type RankSeries } from './RankChart'
import { TransferGraph } from './TransferGraph'
import { TYPOLOGY_LABEL, type Edge, type MuleFacts } from '../data'

const STEP_MS = 700
const ROLE_TEXT: Record<string, string> = { source: 'a source', destination: 'an exit', collector: 'a collector', disperser: 'a disperser' }

type Props = {
  acct: number; title: string; start: number; first: number; last: number
  series: RankSeries[]; edges: Edge[]; mule: MuleFacts | null
  role: string | null // role of a case member that is not a mule
  reveal: boolean
  agreed: boolean // ranks and alerts summarise three runs, not one
}
const days = (n: number) => `${n} ${n === 1 ? 'day' : 'days'}`

// What an alert on day d was worth, against the milestones of the case
function verdict(d: number, mule: MuleFacts | null): { tone: string; text: string } {
  if (!mule) return { tone: 'normal', text: 'false alarm' }
  if (d < mule.onset) return { tone: 'mule_late', text: `${days(mule.onset - d)} before the dirty money arrived, does not count` }
  if (d > mule.completion) return { tone: 'mule_finished', text: 'after the case ended' }
  if (mule.first_outflow == null) return { tone: 'mule_early', text: 'in time' }
  if (d < mule.first_outflow) return { tone: 'mule_early', text: `in time, ${days(mule.first_outflow - d)} before the money left` }
  return { tone: 'mule_late', text: d === mule.first_outflow ? 'too late, the money left that day' : `too late, ${days(d - mule.first_outflow)} after the money left` }
}

export function AccountReplay({ acct, title, start, first, last, series, edges, mule, role, reveal, agreed }: Props) {
  const [day, setDay] = useState(start)
  const [playing, setPlaying] = useState(false)
  // One day per step while playing; stops on the last day
  useEffect(() => {
    if (!playing) return
    const t = setTimeout(() => (day >= last ? setPlaying(false) : setDay(day + 1)), STEP_MS)
    return () => clearTimeout(t)
  }, [playing, day, last])
  const play = () => { if (!playing && day >= last) setDay(first); setPlaying(!playing) }
  const pick = (d: number) => { setPlaying(false); setDay(d) }

  const marks: Milestone[] = !reveal || !mule ? [] : [
    { day: mule.onset, label: 'dirty money in' },
    ...(mule.first_outflow != null && mule.first_outflow !== mule.onset ? [{ day: mule.first_outflow, label: 'money out' }] : []),
  ].filter((m) => m.day >= first && m.day <= last)
  const own = edges.filter((e) => (e[0] === acct || e[1] === acct) && e[2] <= day).reverse()

  return (
    <div className="replay">
      <section className="box">
        <div className="box-head"><h2>Account {acct}</h2><span>{title}</span></div>
        <div className="box-body">
          <div className="answer">
            {!reveal ? <p>Is this account a mule? Replay the days, then use Show answers.</p> : (
              <>
                <p>{mule ? <><strong>Mule</strong>, {(TYPOLOGY_LABEL[mule.typology] ?? mule.typology).toLowerCase()}. Dirty money arrives on
                  day {mule.onset}{mule.first_outflow != null && <> and first leaves on day {mule.first_outflow}</>}.</>
                  : role ? <><strong>Not a mule</strong>: {ROLE_TEXT[role] ?? role} of a laundering case.</> : <><strong>Not a mule</strong>: a normal account.</>}</p>
                <ul>
                  {series.map((s) => (
                    <li key={s.name}><i style={{ background: s.color }} /><span>{s.name}</span>
                      {s.alerts.length === 0 ? <em>no alert in these days</em>
                        : s.alerts.map((d) => { const v = verdict(d, mule); return <em key={d} className={`tag ${v.tone}`}>day {d}: {v.text}</em> })}
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        </div>
      </section>

      {/* Stays in view while the charts below are scrolled */}
      <div className="case-controls replay-bar">
        <Button variant="secondary" onClick={play}>{playing ? 'Pause' : 'Play'}</Button>
        <input type="range" min={first} max={last} value={day} aria-label="Replay day" onChange={(e) => pick(Number(e.target.value))} />
        <span className="case-day">Day {day}</span>
      </div>

      <section className="box">
        <div className="box-head"><h2>Daily rank</h2><span>1 = most suspicious account of the day</span></div>
        <div className="box-body">
          <RankChart series={series} first={first} last={last} day={day} marks={marks} onPick={pick} />
          <p className="muted small">{agreed ? 'A line is the median rank of three runs, a star an alert by at least two of them.' : 'A star is an alert of this run.'} Each
            day the 10 highest accounts that were not alerted in the last 30 days are alerted, so an alert can also come from
            rank 20 or 30. Click the chart to jump to a day.</p>
        </div>
      </section>

      <section className="box">
        <div className="box-head"><h2>Money around the account</h2>
          <div className="legend"><span><i className="line" style={{ background: 'var(--text-muted)' }} />transfer</span>
            {reveal && <span><i className="line" style={{ background: 'var(--c-mule)' }} />dirty money</span>}</div></div>
        <div className="box-body">
          <TransferGraph focus={acct} edges={edges} day={day} reveal={reveal} />
          <p className="muted small">Transfers from day {first} to day {day}; those of the day move. Hover a line for amounts.</p>
          <details className="numbers">
            <summary>{own.length} transfers of the account so far</summary>
            <div className="scroll">
              <table>
                <thead><tr><th>Day</th><th>Direction</th><th>Partner</th><th className="num">Amount</th></tr></thead>
                <tbody>{own.map(([a, b, d, x, bad], i) => (
                  <tr key={i} className={reveal && bad ? 'illicit' : ''}>
                    <td>{d}</td><td>{a === acct ? 'Out' : 'In'}</td><td>{a === acct ? b : a}</td><td className="num">{x.toLocaleString('en-US')}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </details>
        </div>
      </section>
    </div>
  )
}
