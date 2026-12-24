// Methodology page: seven decisions told by scrolling (or with the buttons and up/down keys) over one figure of a real mule
import { useCallback, useEffect, useRef, useState } from 'react'
import { Button } from '@arclux/arc-ui-react/Button'
import { MethodFigure } from '../components/MethodFigure'
import { loadJson, pct, type MethodExample } from '../data'

const STEPS = [
  { title: 'Score at the end of each day', body: 'When day t ends, every regular account (at least 20 transfers so far) gets a suspicion score. The score reads only transfers dated on or before t; later ones do not exist for the model.',
    note: 'The simulated data carries the day of a transfer, not the hour, so one day is the smallest step.' },
  { title: 'Describe the account in three windows', body: '72 features summarise the last 1, 7 and 30 days: amounts, partners, new partners, timing, money passed on. On day 661 this account received four transfers, and three of the four senders were new to it.',
    note: 'All windows end on the scoring day. Graph models also read the transfers themselves.' },
  { title: 'Label by day', body: 'A mule is a positive example from the day dirty money first arrives to the end of its case. Before that it is a normal account. Afterwards it has no label, but it stays in the ranking and can still take an alert.',
    note: 'Sources, exits and one-sided hubs of a case stay in as hard negatives.' },
  { title: 'Split by time', body: 'Models learn from the first 60% of the days, are chosen on the next 15% and are measured on the last 25%. Nothing from the test days is used to choose anything.',
    note: 'The split is by time and not by account: a bank scores the same customers every day.' },
  { title: 'Alert 10 new accounts a day', body: 'The 10 highest accounts become alerts, and an alerted account then rests for 30 days. LightGBM alerted this account on day 657, after a normal transfer from a new sender, so it was resting when the dirty money came.',
    note: '10 a day is an assumed review capacity. 5, 20 and 50 are reported as well.' },
  { title: 'Count only alerts that come in time', body: 'An alert counts when it falls on or after the day the dirty money arrives and before the day it first leaves. The main measure is the share of mules with such an alert.',
    note: 'Mules that forward on the day they receive cannot be caught by an end-of-day alert and are left out of this measure: 173 of the 219 test mules remain on the main data.' },
  { title: 'Compare on new banks', body: 'The main comparisons were written down first, then tested once on newly simulated banks. A difference counts only if its interval and the correction for several comparisons allow it.',
    note: 'A single good training run is not evidence: each model is trained three times.' },
]
const FEATURE_ROWS: [string, string, (v: number) => string][] = [
  ['n_in', 'Transfers received', String], ['amt_in', 'Amount received', (v) => Math.round(v).toLocaleString('en-US')],
  ['new_share_in', 'Senders that are new', (v) => pct(v)], ['n_out', 'Transfers sent', String],
  ['imbalance', 'Balance of sent and received', (v) => v.toFixed(2)],
]

export function Methodology() {
  const [step, setStep] = useState(0)
  const [data, setData] = useState<MethodExample | null>(null)
  const items = useRef<(HTMLLIElement | null)[]>([])
  useEffect(() => { loadJson<MethodExample>('main/method.json').then(setData) }, [])

  // The step crossing the middle of the screen is the current one
  useEffect(() => {
    const seen = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting) setStep(items.current.indexOf(e.target as HTMLLIElement))
    }), { rootMargin: '-49% 0px -49% 0px' })
    items.current.forEach((el) => { if (el) seen.observe(el) })
    return () => seen.disconnect()
  }, [])

  const go = useCallback((i: number) => {
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    items.current[i]?.scrollIntoView({ block: 'center', behavior: calm ? 'auto' : 'smooth' })
  }, [])
  // Up and down move one step; at either end the page scrolls as usual
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const to = e.key === 'ArrowDown' ? step + 1 : e.key === 'ArrowUp' ? step - 1 : -1
      if (to < 0 || to >= STEPS.length || (e.target as HTMLElement).closest('input, arc-select, arc-segmented-control, arc-command-palette')) return
      e.preventDefault()
      go(to)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [step, go])

  return (
    <article>
      <div className="page-head"><div>
        <h1>Seven decisions that define the task</h1>
        <p>One real mule of the test period, followed through every step. Scroll, or use the buttons and the up and down keys.</p>
      </div></div>
      <div className="story">
        <ol className="story-steps">
          {STEPS.map((s, i) => (
            <li key={s.title} ref={(el) => { items.current[i] = el }} className={i === step ? 'on' : ''} aria-current={i === step ? 'step' : undefined}>
              <button onClick={() => go(i)}><span className="step-no">{i + 1}</span><h2>{s.title}</h2></button>
              <p>{s.body}</p>
              <p className="muted small">{s.note}</p>
            </li>
          ))}
        </ol>
        <div className="story-figure">
          <section className="box">
            {/* On top, so the buttons stay put while the figure changes height */}
            <div className="story-nav">
              <Button variant="secondary" disabled={step === 0} onClick={() => go(step - 1)}>Previous</Button>
              <span>{step + 1} of {STEPS.length}</span>
              <Button variant="primary" disabled={step === STEPS.length - 1} onClick={() => go(step + 1)}>Next</Button>
            </div>
            <div className="box-body">
              {data && <MethodFigure step={step} data={data} />}
              {data && step === 1 && (
                <table className="compact">
                  <thead><tr><th>Day {data.day}</th><th className="num">1 day</th><th className="num">7 days</th><th className="num">30 days</th></tr></thead>
                  <tbody>{FEATURE_ROWS.map(([key, label, show]) => (
                    <tr key={key}><td>{label}</td>{['1', '7', '30'].map((w) => {
                      const v = data.features[w][key]
                      return <td key={w} className="num">{v == null ? '–' : show(v)}</td>
                    })}</tr>
                  ))}</tbody>
                </table>
              )}
            </div>
          </section>
        </div>
      </div>
    </article>
  )
}
