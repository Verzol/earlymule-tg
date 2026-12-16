// Page 3: research timeline, milestones and the data fixes found on the way
const MILESTONES = [
  { when: 'Oct 2026', what: 'Research plan, AMLSim fork and ground truth with onset and forwarding days.' },
  { when: 'Nov 2026', what: 'Point-in-time features, daily LightGBM, evaluation protocol fixed before the main runs.' },
  { when: 'Nov 2026', what: 'Data audit: shortcut signals from how the simulator picks new partners; fixed in the simulator.' },
  { when: 'Nov–Dec 2026', what: 'Graph models on Kaggle GPUs: TGN, role-transition step, STA-GT-inspired, DyGFormer.' },
  { when: 'Dec 2026', what: 'Harder data levels; counterparty features recover part of the lost early detection.' },
]

export function Process() {
  return (
    <article>
      <h1>Process</h1>
      <ol className="timeline">
        {MILESTONES.map((m) => (
          <li key={m.what}><time>{m.when}</time><p>{m.what}</p></li>
        ))}
      </ol>
    </article>
  )
}
