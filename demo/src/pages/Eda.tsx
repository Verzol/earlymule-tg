// Exploratory analysis page: time to forward, features around the first illicit inflow, group overlap and daily ranks
import { useEffect, useState } from 'react'
import { SegmentedControl } from '@arclux/arc-ui-react/SegmentedControl'
import { Select } from '@arclux/arc-ui-react/Select'
import { Option } from '@arclux/arc-ui-react/Option'
import { BandLine, Columns, type Series } from '../components/charts'
import {
  FEATURE_INFO, MULE_TYPOLOGIES, OTHER_FEATURES, TYPOLOGY_LABEL, loadJson, pct, type DatasetKey, type EdaFile, type FeatureKey, type Share,
} from '../data'

const MULE = 'var(--c-mule)'
const NORMAL = 'var(--c-normal)'
const PASS = 'var(--c-pass)'
const FEATURES = Object.keys(FEATURE_INFO) as FeatureKey[]
const ABOVE: [string, string][] = [
  ['pass_through_middle', 'Middle accounts of pass-through groups'], ['pass_through_other', 'Other accounts of pass-through groups'],
  ['active_mule', 'Mules active that day'], ['other_member', 'Other case members'], ['other', 'Every other account'],
]
const isFeature = (f: string): f is FeatureKey => f in FEATURE_INFO

function formatter(unit: 'share' | 'count' | 'days') {
  return unit === 'share' ? (v: number) => pct(v) : (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1))
}

export function Eda() {
  const [level, setLevel] = useState<DatasetKey>('main')
  const [typology, setTypology] = useState('all')
  const [feature, setFeature] = useState<FeatureKey>('new_share_in_7d')
  const [data, setData] = useState<EdaFile | null>(null)
  useEffect(() => {
    let live = true
    loadJson<EdaFile>(`${level}/eda.json`).then((d) => { if (live) setData(d) })
    return () => { live = false }
  }, [level])

  const head = (
    <>
      <div className="page-head"><div>
        <h1>What a mule looks like before it forwards</h1>
        <p>The signals weaken on the harder levels but do not disappear. Far more normal accounts show them on the same day.</p>
      </div></div>
      <div className="filters">
        <div><span className="field-label">Dataset</span>
          <SegmentedControl value={level} aria-label="Dataset" onArcChange={(e) => setLevel(e.detail.value as DatasetKey)}>
            <Option value="main">Main</Option><Option value="moderate">Moderate</Option><Option value="hard">Hard</Option>
          </SegmentedControl></div>
        <Select label="Laundering pattern" value={typology} onArcChange={(e) => setTypology(e.detail.value)}>
          <Option value="all">All patterns</Option>
          {MULE_TYPOLOGIES.map((t) => <Option key={t} value={t}>{TYPOLOGY_LABEL[t]}</Option>)}
        </Select>
        <Select label="Feature" value={feature} onArcChange={(e) => setFeature(e.detail.value as FeatureKey)}>
          {FEATURES.map((f) => <Option key={f} value={f}>{FEATURE_INFO[f].label}</Option>)}
        </Select>
      </div>
    </>
  )
  if (!data) return <article>{head}</article>

  const gap = data.gaps[typology]
  const total = gap.counts.reduce((a, b) => a + b, 0)
  const info = FEATURE_INFO[feature]
  const dist = data.distributions[feature]
  const traj = data.trajectories[typology]
  const mules = typology === 'all' ? dist.mule : dist.by_typology[typology]
  // "No value" (no transfer to measure in the window) is a bar of its own, since it differs most between the groups
  const bars = (name: string, color: string, s: Share): Series => ({ name, color, values: [...s.bins, s.missing] })
  const groups = [bars('Mules', MULE, mules), bars('Normal accounts', NORMAL, dist.control)]
  if (dist.pass_through) groups.push(bars('Pass-through accounts', PASS, dist.pass_through))
  const patternName = typology === 'all' ? 'all patterns' : TYPOLOGY_LABEL[typology].toLowerCase()

  return (
    <article>
      {head}
      <div className="kpis">
        <div className="kpi"><div className="kpi-value">{gap.median} {gap.median === 1 ? 'day' : 'days'}</div>
          <div className="kpi-label">Median from first illicit inflow to first illicit outflow</div></div>
        <div className="kpi"><div className="kpi-value">{pct(gap.same_day, 1)}</div>
          <div className="kpi-label">Of mules forward on the day the money arrives</div></div>
        <div className="kpi"><div className="kpi-value">{pct(data.ranks.bins[0], 1)}</div>
          <div className="kpi-label">Of test mules rank in the top 10 on their decision day, all patterns</div></div>
        <div className="kpi"><div className="kpi-value">{Math.round(data.ranks.median).toLocaleString('en-US')}</div>
          <div className="kpi-label">Median rank of a test mule on its decision day, all patterns</div></div>
      </div>

      <div className="pair">
        <section className="box">
          <div className="box-head"><h2>How long the money stays</h2><span>{total.toLocaleString('en-US')} mules, {patternName}</span></div>
          <div className="box-body">
            <Columns label="Days from first illicit inflow to first illicit outflow" xLabel="Days to the first illicit outflow"
                     labels={gap.counts.map((_, i) => (i === gap.counts.length - 1 ? `${i}+` : String(i)))}
                     series={[{ name: 'Mules', color: MULE, values: gap.counts.map((c) => c / total) }]}
                     tipTitle={(l) => (l === '1' ? '1 day' : `${l} days`)} />
            <p className="muted small">The bar at 0 cannot be caught in time by an end-of-day alert.</p>
          </div>
        </section>
        <section className="box">
          <div className="box-head"><h2>The feature around day 0</h2><span>{info.label}</span></div>
          <div className="box-body">
            <BandLine label={`${info.label} around the first illicit inflow`} xs={data.offsets} line={traj[feature]} counts={traj.n}
                      reference={data.control_band[feature]} color={MULE} refColor={NORMAL} name="Mules" refName="Normal accounts"
                      format={formatter(info.unit)} />
            <p className="muted small">Mules leave the count once their case ends. Accounts with no value that day are left out.</p>
          </div>
        </section>
      </div>

      <section className="box">
        <div className="box-head"><h2>Mules against other accounts on the decision day</h2><span>{info.label}</span></div>
        <div className="box-body">
          <Columns wide label={`${info.label}: share of accounts per group`} xLabel={info.label} labels={[...dist.labels, 'no value']} series={groups} />
          <p className="muted small">Decision day: the end of the day before a mule's first illicit outflow, the last chance for an
            alert in time. {mules.n.toLocaleString('en-US')} mules against {dist.control.n.toLocaleString('en-US')} random normal
            accounts{dist.pass_through ? ' and every middle account of a pass-through group' : ''} on the same days. For mules that
            forward on day 0 this day is before the case starts. "No value": nothing to measure in the window.</p>
        </div>
      </section>

      <div className="pair">
        <section className="box">
          <div className="box-head"><h2>Best single features</h2><span>ROC-AUC, all patterns</span></div>
          <div className="box-body">
            <ul className="hbars">
              {data.separation.slice(0, 8).map((s) => {
                const known = isFeature(s.feature)
                const body = (
                  <>
                    <span className="hbar-name">{isFeature(s.feature) ? FEATURE_INFO[s.feature].label : OTHER_FEATURES[s.feature] ?? <code>{s.feature}</code>}</span>
                    <span className="hbar-track"><i style={{ width: `${(s.auc - 0.5) * 200}%` }} /></span><b>{s.auc.toFixed(2)}</b>
                  </>
                )
                return (
                  <li key={s.feature} title={`Median ${s.median_mule ?? '–'} for mules, ${s.median_other ?? '–'} for normal accounts${s.lower ? ' (lower in mules)' : ''}`}>
                    {known ? <button className={s.feature === feature ? 'on' : ''} onClick={() => setFeature(s.feature as FeatureKey)}>{body}</button>
                      : <div>{body}</div>}
                  </li>
                )
              })}
            </ul>
            <p className="muted small">Bars start at 0.5, a coin flip. Click a feature that has a chart to load it above.</p>
          </div>
        </section>
        <section className="box">
          <div className="box-head"><h2>Rank on the decision day</h2><span>LightGBM, {data.ranks.n} test mules</span></div>
          <div className="box-body">
            <Columns label="Daily rank of test mules on the decision day" xLabel="Rank among all scored accounts that day"
                     labels={data.ranks.labels} series={[{ name: 'Mules', color: MULE, values: data.ranks.bins }]} tipTitle={(l) => `Rank ${l}`} />
            <table className="compact">
              <thead><tr><th>Above a missed mule, median</th><th className="num">Accounts</th></tr></thead>
              <tbody>{ABOVE.filter(([k]) => level !== 'main' || !k.startsWith('pass')).map(([k, l]) => (
                <tr key={k}><td>{l}</td><td className="num">{Math.round(data.ranks.above[k]).toLocaleString('en-US')}</td></tr>
              ))}</tbody>
            </table>
            <p className="muted small">One day only, and mules that forward on day 0 are included. The early-detection score also counts
              alerts on earlier days of the case, so it is higher.</p>
          </div>
        </section>
      </div>
    </article>
  )
}
