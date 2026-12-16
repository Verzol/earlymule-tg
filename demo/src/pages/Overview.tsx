// Page 1 as a dashboard: key numbers, the animated life of a mule, key findings and the headline result per dataset
import { useEffect, useState } from 'react'
import { Icon } from '@arclux/arc-ui-react/Icon'
import { Button } from '@arclux/arc-ui-react/Button'
import { Timeline } from '@arclux/arc-ui-react/Timeline'
import { TimelineItem } from '@arclux/arc-ui-react/TimelineItem'
import { MuleFlow } from '../components/MuleFlow'
import { DATASETS, loadJson, type Summary } from '../data'

// Main dataset facts (docs/data_spec.md section 1)
const KPIS = [
  { icon: 'users', value: '96,344', label: 'Accounts in one simulated bank', tone: '' },
  { icon: 'banknote', value: '1.79M', label: 'Transfers over 720 days', tone: '' },
  { icon: 'shield-alert', value: '942', label: 'Mules, 0.98% of accounts', tone: 'warn' },
]
// Findings in the order the thesis argues them (evaluation_protocol sections 10-12, harder_signals)
const FINDINGS = [
  ['Early alerts are possible', 'On the main data 9 in 10 mules are alerted before their first illicit outflow, with 10 alerts a day.'],
  ['Graphs do not beat features', 'No graph model is shown better than LightGBM with counterparty features on any dataset.'],
  ['Who pays the account matters', 'Counterparty features add 8 to 11 points on the main and moderate data.'],
  ['Harder data moves the alert later', 'With legitimate pass-through accounts, most mules are still caught, but after the money moved.'],
]

export function Overview() {
  const [summary, setSummary] = useState<Summary | null>(null)
  useEffect(() => { loadJson<Summary>('summary.json').then(setSummary) }, [])
  const best = summary?.rows.find((r) => r.model === 'LightGBM + counterparty')
  const main = best?.main?.before_forwarding

  return (
    <article>
      <div className="page-head">
        <div>
          <h1>Catch the mule before the money moves on</h1>
          <p>Early detection of money mule accounts on simulated bank transfers, scored at the end of every day.</p>
        </div>
        <Button variant="secondary" size="sm" href="#/replay">Open alert replay</Button>
      </div>

      <div className="kpis">
        {KPIS.map((k) => (
          <div key={k.label} className="kpi">
            <div className={`kpi-icon ${k.tone}`}><Icon name={k.icon} size="sm" /></div>
            <div className="kpi-value">{k.value}</div>
            <div className="kpi-label">{k.label}</div>
          </div>
        ))}
        <div className="kpi">
          <div className="kpi-icon ok"><Icon name="clock" size="sm" /></div>
          <div className="kpi-value">{main != null ? `${(main * 100).toFixed(1)}%` : '–'}</div>
          <div className="kpi-label">Mules alerted before forwarding</div>
        </div>
      </div>

      <div className="board">
        <section className="box">
          <div className="box-head"><h2>Life of a mule</h2><span>Illustrative account</span></div>
          <div className="box-body"><MuleFlow /></div>
        </section>
        <section className="box">
          <div className="box-head"><h2>Key findings</h2></div>
          <div className="box-body">
            <Timeline label="Key findings">
              {FINDINGS.map(([h, d]) => <TimelineItem key={h} heading={h}>{d}</TimelineItem>)}
            </Timeline>
          </div>
        </section>
      </div>

      <section className="box">
        <div className="box-head"><h2>Alerted before the first illicit outflow</h2>
          <span>LightGBM + counterparty · 10 alerts per day · mean of 3 runs</span></div>
        <div className="box-body bars">
          {DATASETS.map((d) => {
            const c = best?.[d.key]
            return (
              <div key={d.key} className="bar-row">
                <span className="bar-label">{d.label}</span>
                <span className="bar-track"><span className="bar-fill" style={{ width: `${(c?.before_forwarding ?? 0) * 100}%` }} /></span>
                <span className="bar-value">{c ? `${(c.before_forwarding * 100).toFixed(1)}%` : '–'}</span>
              </div>
            )
          })}
        </div>
      </section>
    </article>
  )
}
