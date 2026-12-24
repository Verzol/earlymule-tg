// Data page: size of each simulated bank, replayable example cases per laundering pattern, and the six difficulty changes
import { useEffect, useState } from 'react'
import { SegmentedControl } from '@arclux/arc-ui-react/SegmentedControl'
import { Option } from '@arclux/arc-ui-react/Option'
import { Icon } from '@arclux/arc-ui-react/Icon'
import { CaseGraph } from '../components/CaseGraph'
import { DATASETS, TYPOLOGY_LABEL, loadJson, type CaseFile, type DatasetKey, type Summary } from '../data'

// Who counts as a mule in each pattern (docs/data_spec.md section 3); the last one is legitimate and only on harder data
const PATTERNS: [string, string][] = [
  ['mule_fan_in_out', 'One mule collects from several sources and pays several exits.'],
  ['mule_relay_chain', 'Every account between the source and the exit passes the money on.'],
  ['mule_collect_exit', 'A mule gathers money from several sources and sends it to one exit.'],
  ['mule_collect_disperse', 'A collecting mule and its relays spread the money out.'],
  ['cycle', 'Money goes round a loop of accounts and returns to where it started.'],
  ['fan_in', 'A hub that only receives. Suspicious, but not a mule: nothing is passed on.'],
  ['fan_out', 'A hub that only sends. Suspicious, but not a mule: it never received the money.'],
  ['pass_through', 'Legitimate accounts that receive and forward like mules. They exist only on the harder levels.'],
]
// The six changes of the harder levels: measured value per level as [from, to] on a 0..max track (docs/data_spec.md section 12)
type Knob = { name: string; why: string; max: number; values: Record<DatasetKey, [number, number]>; text: Record<DatasetKey, string> }
const KNOBS: Knob[] = [
  { name: 'Normal accounts with a new partner in the last week', why: 'A new sender no longer gives a mule away.', max: 100,
    values: { main: [0, 17.4], moderate: [0, 39.1], hard: [0, 74.9] }, text: { main: '17.4%', moderate: '39.1%', hard: '74.9%' } },
  { name: 'Legitimate pass-through accounts', why: 'They forward 70–95% within 0–2 days, as mules do.', max: 2500,
    values: { main: [0, 0], moderate: [0, 1000], hard: [0, 2500] }, text: { main: 'none', moderate: '1,000', hard: '2,500' } },
  { name: 'Share of the money a mule sends on', why: 'No fixed 90% to look for.', max: 100,
    values: { main: [89, 91], moderate: [62, 93], hard: [34, 92] }, text: { main: '89–91%', moderate: '62–93%', hard: '34–92%' } },
  { name: 'Median illicit amount', why: 'Closer to a normal transfer, whose median is 550.', max: 550,
    values: { main: [0, 156], moderate: [0, 480], hard: [0, 445] }, text: { main: '156', moderate: '480', hard: '445' } },
  { name: 'Mules already paid by a case member before the case', why: 'The dirty money comes from a known partner.', max: 100,
    values: { main: [0, 14], moderate: [0, 37.1], hard: [0, 79.5] }, text: { main: '14%', moderate: '37.1%', hard: '79.5%' } },
  { name: 'Mules used in two cases', why: 'A mule can have a history as a mule.', max: 100,
    values: { main: [0, 0], moderate: [0, 10.2], hard: [0, 24.9] }, text: { main: '0%', moderate: '10.2%', hard: '24.9%' } },
]
const n = (v: number) => v.toLocaleString('en-US')

export function Data() {
  const [level, setLevel] = useState<DatasetKey>('main')
  const [files, setFiles] = useState<Partial<Record<DatasetKey, CaseFile>>>({})
  const [summary, setSummary] = useState<Summary | null>(null)
  const [chosen, setChosen] = useState('mule_fan_in_out')
  const [example, setExample] = useState(0)
  useEffect(() => { loadJson<Summary>('summary.json').then(setSummary) }, [])
  useEffect(() => { loadJson<CaseFile>(`${level}/cases.json`).then((f) => setFiles((old) => ({ ...old, [level]: f }))) }, [level])

  const file = files[level]
  const facts = file?.facts
  // Pass-through groups do not exist on the main dataset; the first pattern is shown there instead
  const pattern = level === 'main' && chosen === 'pass_through' ? 'mule_fan_in_out' : chosen
  const cases = file?.cases.filter((c) => c.typology === pattern) ?? []
  const shown = cases[Math.min(example, cases.length - 1)]
  const caught = summary?.rows.find((r) => r.model === 'LightGBM')?.[level]?.before_forwarding
  const kpis = [
    { icon: 'users', value: facts && n(facts.accounts), label: 'Accounts in one simulated bank', tone: '' },
    { icon: 'banknote', value: facts && n(facts.transfers), label: 'Transfers over 720 days', tone: '' },
    { icon: 'git-branch', value: facts && n(facts.illicit), label: `Illicit transfers in ${facts ? n(facts.cases) : '–'} cases`, tone: 'warn' },
    { icon: 'shield-alert', value: facts && n(facts.mules), label: `Mules, ${facts ? ((100 * facts.mules) / facts.accounts).toFixed(2) : '–'}% of accounts`, tone: 'warn' },
  ]

  return (
    <article>
      <div className="page-head">
        <div>
          <h1>A simulated bank with known mules</h1>
          <p>Banks do not publish which accounts were mules or when they started. AMLSim, changed for this thesis, gives
            every mule a known first illicit inflow, first illicit outflow and end of case.</p>
        </div>
        <SegmentedControl value={level} aria-label="Dataset" onArcChange={(e) => setLevel(e.detail.value as DatasetKey)}>
          <Option value="main">Main</Option><Option value="moderate">Moderate</Option><Option value="hard">Hard</Option>
        </SegmentedControl>
      </div>

      <div className="kpis">
        {kpis.map((k) => (
          <div key={k.icon} className="kpi">
            <div className={`kpi-icon ${k.tone}`}><Icon name={k.icon} size="sm" /></div>
            <div className="kpi-value">{k.value ?? '–'}</div>
            <div className="kpi-label">{k.label}</div>
          </div>
        ))}
      </div>

      <div className="explorer">
        <section className="box">
          <div className="box-head"><h2>Laundering patterns</h2><span>mules</span></div>
          <ul className="pick">
            {PATTERNS.filter(([key]) => key !== 'pass_through' || level !== 'main').map(([key]) => (
              <li key={key}>
                <button className={key === pattern ? 'on' : ''} aria-pressed={key === pattern}
                        onClick={() => { setChosen(key); setExample(0) }}>
                  <span>{TYPOLOGY_LABEL[key]}</span><b>{n(facts?.by_typology[key] ?? 0)}</b>
                </button>
              </li>
            ))}
          </ul>
        </section>
        <section className="box">
          <div className="box-head">
            <h2>{TYPOLOGY_LABEL[pattern]}</h2>
            <div className="chips">
              {cases.map((c, i) => (
                <button key={c.alert} className={c === shown ? 'on' : ''} aria-pressed={c === shown} onClick={() => setExample(i)}>
                  {pattern === 'pass_through' ? 'Group' : 'Case'} {c.alert}
                </button>
              ))}
            </div>
          </div>
          <div className="box-body">
            <p className="note">{PATTERNS.find(([key]) => key === pattern)![1]}</p>
            {shown && <CaseGraph key={`${level}-${shown.alert}`} data={shown} />}
            <p className="muted small">Real transfers of the simulation: day and amount on each line, account number on each
              card. Cases of typical size for their pattern.{pattern === 'pass_through' && ' Only the first episode is shown; the group repeats every 7 to 30 days.'}</p>
          </div>
        </section>
      </div>

      <section className="box">
        <div className="box-head"><h2>What makes a level harder</h2>
          <span>LightGBM alerts {caught != null ? `${(caught * 100).toFixed(1)}%` : '–'} of mules before forwarding on this level</span></div>
        <div className="box-body knobs">
          {KNOBS.map((k) => {
            const [a, b] = k.values[level]
            return (
              <div key={k.name} className="knob">
                <div><strong>{k.name}</strong><span>{k.why}</span></div>
                <span className="knob-track"><i style={{ left: `${(100 * a) / k.max}%`, width: `${(100 * (b - a)) / k.max}%` }} /></span>
                <b>{k.text[level]}</b>
                <span className="knob-all">{DATASETS.map((d) => k.text[d.key]).join(' · ')}</span>
              </div>
            )
          })}
        </div>
        <p className="muted small knob-foot">Measured after generation. The last column lists main, moderate and hard. The level
          settings were fixed before the data was generated and were not tuned on model results.</p>
      </section>
    </article>
  )
}
