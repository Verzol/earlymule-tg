// System page: the clickable pipeline, the architecture of every model, and the checks that keep the answers out of the inputs
import { useState } from 'react'
import { NodeDiagram } from '../components/NodeDiagram'
import { Tex } from '../components/Tex'
import { MODEL_VIEWS, PIPELINE, type Detail, type Diagram } from '../models'

// The main items of the leakage audit (reports/data_leakage_audit.md); all 13 are closed
const CHECKS = [
  ['Later transfers', 'Every window and every daily graph ends on the scoring day. Tests change later transfers and check that the scores stay the same.'],
  ['Scaling', 'Neural inputs are scaled with averages of the training days only.'],
  ['Labels', 'No feature reads the ground truth. The files sent to the training machines hold no test labels.'],
  ['Simulator-only columns', 'Loading a column such as the illicit flag or the case number in feature code raises an error.'],
  ['Account number', 'It is a key and never an input, because low numbers are more active in the simulator.'],
  ['The calendar', 'Features that only grow with time, such as the total number of transfers, are left out.'],
]
// Seed 0 of LightGBM on the main dataset (docs/evaluation_protocol.md section 7, shuffled labels)
const SHUFFLE = [['True training labels', 0.821], ['Shuffled training labels', 0.012], ['Random ranking', 0.001]] as const

// A diagram with the explanation of its chosen box underneath
function Explained({ diagram, label }: { diagram: Diagram; label: string }) {
  const [selected, setSelected] = useState(diagram.start)
  // The three window boxes of EarlyMule-TG share one explanation
  const detail: Detail = diagram.details[selected] ?? diagram.details.w1
  return (
    <>
      <NodeDiagram {...diagram} label={label} selected={selected} onSelect={setSelected} />
      <div className="dia-detail" aria-live="polite">
        <div><h3>{detail.title}</h3><p>{detail.text}</p></div>
        {detail.tex && <div className="dia-tex">{detail.tex.map((t) => <Tex key={t} block>{t}</Tex>)}</div>}
        {detail.facts && <dl className="facts">{detail.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{k === 'Code' ? <code>{v}</code> : v}</dd></div>)}</dl>}
      </div>
    </>
  )
}

export function System() {
  const [key, setKey] = useState('emtg')
  const model = MODEL_VIEWS.find((m) => m.key === key)!
  return (
    <article>
      <div className="page-head"><div>
        <h1>System and models</h1>
        <p>From simulated transfers to 10 alerts a day. Click any box to see what goes in, what comes out and where the code is.</p>
      </div></div>

      <section className="box">
        <div className="box-head"><h2>Pipeline</h2>
          <div className="legend"><span><i className="hollow" />what models read</span><span><i style={{ background: 'var(--accent-primary)' }} />scores and alerts</span>
            <span><i className="line dashed" />ground truth</span></div></div>
        <div className="box-body"><Explained diagram={PIPELINE} label="Pipeline from simulated transfers to evaluation" /></div>
      </section>

      <section className="box">
        <div className="box-head"><h2>Models</h2>
          <div className="chips">
            {MODEL_VIEWS.map((m) => <button key={m.key} className={m.key === key ? 'on' : ''} aria-pressed={m.key === key} onClick={() => setKey(m.key)}>{m.name}</button>)}
          </div></div>
        <div className="box-body">
          <p className="note">{model.summary} <span className="muted">Sees: {model.past}.</span></p>
          <Explained key={key} diagram={model.diagram} label={`Architecture of ${model.name}`} />
        </div>
      </section>

      <div className="board">
        <section className="box">
          <div className="box-head"><h2>Keeping the future and the answers out</h2><span>13 checks, all closed</span></div>
          <div className="box-body"><dl className="terms two">{CHECKS.map(([t, d]) => <div key={t}><dt>{t}</dt><dd>{d}</dd></div>)}</dl></div>
        </section>
        <section className="box">
          <div className="box-head"><h2>Does it learn the right thing?</h2></div>
          <div className="box-body">
            <ul className="hbars shuffle">
              {SHUFFLE.map(([name, v]) => (
                <li key={name}><div><span className="hbar-name">{name}</span><span className="hbar-track"><i style={{ width: `${v * 100}%` }} /></span><b>{(v * 100).toFixed(1)}%</b></div></li>
              ))}
            </ul>
            <p className="muted small">Share of mules alerted in time by LightGBM, one run on the main data. With shuffled labels the result drops to
              almost nothing, so no input gives the answer away by itself.</p>
          </div>
        </section>
      </div>
    </article>
  )
}
