// Page 3: exploratory analysis of mule behaviour against normal accounts (reports/post_run_eda.md, harder_signals.md)
export function Eda() {
  return (
    <article>
      <p className="eyebrow">Exploratory analysis</p>
      <h1>What a mule looks like before it forwards</h1>
      <p className="lead">Half of all mules forward within two days of their first illicit inflow, and almost a quarter
        on the same day. The window for an early alert is short.</p>
      <ul className="claims">
        <li><strong>2 days</strong> median from first illicit inflow to first illicit outflow; 23.6% on the same day.</li>
        <li><strong>97.6% vs 17.4%</strong> of mules and of regular accounts met a new partner in the 7 days before the decision day (main data).</li>
        <li><strong>18 → 596 → 958</strong> median rank of a mule on its decision day, main to moderate to hard: the signal survives, but far more accounts share it.</li>
      </ul>
    </article>
  )
}
