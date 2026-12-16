// Page 4: the evaluation and modelling method as a sequence of decisions
const STEPS = [
  ['Score at the end of each day', 'Features use only transfers up to the end of the scoring day, as a bank would see them.'],
  ['Describe each account in three windows', '72 features over the last 1, 7 and 30 days: counts, amounts, partners, timing, two-hop flows.'],
  ['Label by day', 'A mule is positive from its first illicit inflow to the end of its case; afterwards it is not labelled but still ranked.'],
  ['Split by time', 'Days 0–431 train, 432–539 validation, 540–719 test. No account-day from the future reaches training.'],
  ['Alert 10 new accounts a day', 'The 10 highest scores become alerts; an alerted account is not alerted again for 30 days.'],
  ['Count only early alerts', 'A mule counts as caught early if its first alert comes before the day of its first illicit outflow.'],
]

export function Methodology() {
  return (
    <article>
      <p className="eyebrow">Methodology</p>
      <h1>Six decisions that define the task</h1>
      <ol className="steps">
        {STEPS.map(([t, d], i) => (
          <li key={t}><span className="step-no">{i + 1}</span><div><h3>{t}</h3><p>{d}</p></div></li>
        ))}
      </ol>
    </article>
  )
}
