// Site shell: seven pages behind hash routes, side navigation, and a presentation mode driven by the arrow keys
import { useEffect, useState } from 'react'
import { Overview } from './pages/Overview'
import { System } from './pages/System'
import { Process } from './pages/Process'
import { Findings } from './pages/Findings'
import { Demo } from './pages/Demo'
import { Limitations } from './pages/Limitations'
import { Reproduce } from './pages/Reproduce'

const PAGES = [
  { path: 'overview', title: 'Overview', Component: Overview },
  { path: 'system', title: 'System', Component: System },
  { path: 'process', title: 'Process', Component: Process },
  { path: 'findings', title: 'Findings', Component: Findings },
  { path: 'demo', title: 'Alert demo', Component: Demo },
  { path: 'limitations', title: 'Limitations', Component: Limitations },
  { path: 'reproduce', title: 'Reproduce', Component: Reproduce },
]

// Index of the page named by the URL hash (#/findings), first page otherwise
function pageFromHash(): number {
  const i = PAGES.findIndex((p) => `#/${p.path}` === window.location.hash)
  return i < 0 ? 0 : i
}

export default function App() {
  const [index, setIndex] = useState(pageFromHash)
  const [present, setPresent] = useState(false)

  useEffect(() => {
    const onHash = () => setIndex(pageFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  // Presentation mode: arrows move between pages; P toggles; Escape leaves. Keys typed in inputs are ignored.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, textarea')) return
      const go = (i: number) => { window.location.hash = `#/${PAGES[Math.max(0, Math.min(PAGES.length - 1, i))].path}` }
      if (e.key === 'p' || e.key === 'P') setPresent((v) => !v)
      else if (e.key === 'Escape') setPresent(false)
      else if (present && (e.key === 'ArrowRight' || e.key === 'PageDown')) go(index + 1)
      else if (present && (e.key === 'ArrowLeft' || e.key === 'PageUp')) go(index - 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, present])

  const { Component, title } = PAGES[index]
  return (
    <div className={present ? 'shell present' : 'shell'}>
      {!present && (
        <nav className="sidebar">
          <a className="brand" href="#/overview">EarlyMule-TG</a>
          <p className="tagline">Early detection of money mule accounts</p>
          <ol>
            {PAGES.map((p, i) => (
              <li key={p.path}>
                <a href={`#/${p.path}`} className={i === index ? 'active' : ''}>{p.title}</a>
              </li>
            ))}
          </ol>
          <button className="present-button" onClick={() => setPresent(true)}>Presentation mode (P)</button>
        </nav>
      )}
      <main className="page">
        <Component />
        {present && (
          <footer className="present-footer">
            <span>{index + 1} / {PAGES.length} · {title}</span>
            <span>← → to move · Esc to leave</span>
          </footer>
        )}
      </main>
    </div>
  )
}
