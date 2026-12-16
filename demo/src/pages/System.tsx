// Page 5: the pipeline from simulated data to alerts and evaluation
const STEPS = [
  { name: 'Simulated bank', text: 'AMLSim generates 80,000 accounts over 720 days, with mule typologies and legitimate look-alikes.' },
  { name: 'Ground truth', text: 'Each mule gets an onset day, a first illicit outflow day and a completion day.' },
  { name: 'Point-in-time features', text: 'Features use only transfers up to the end of the scoring day: windows of 1, 7 and 30 days.' },
  { name: 'Models', text: 'LightGBM on tabular features; temporal graph models (TGN, DyGFormer, STA-GT-inspired, GraphSAGE).' },
  { name: 'Daily alerts', text: 'The top 10 new accounts of each day become alerts; an alerted account rests for 30 days.' },
  { name: 'Evaluation', text: 'Share of mules alerted before their first illicit outflow, with paired bootstrap intervals.' },
]

export function System() {
  return (
    <article>
      <div className="page-head"><div><h1>System</h1></div></div>
      <p className="lead">Six steps from simulated transfers to a daily alert list.</p>
      <ol className="steps">
        {STEPS.map((s, i) => (
          <li key={s.name}><span className="step-no">{i + 1}</span><div><h3>{s.name}</h3><p>{s.text}</p></div></li>
        ))}
      </ol>
    </article>
  )
}
