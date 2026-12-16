// Portal shell (ARC UI app shell): eight pages behind hash routes, sidebar, theme toggle, presentation mode
import { useEffect, useState } from 'react'
import { AppShell } from '@arclux/arc-ui-react/AppShell'
import { TopBar } from '@arclux/arc-ui-react/TopBar'
import { Sidebar } from '@arclux/arc-ui-react/Sidebar'
import { SidebarSection } from '@arclux/arc-ui-react/SidebarSection'
import { SidebarLink } from '@arclux/arc-ui-react/SidebarLink'
import { Button } from '@arclux/arc-ui-react/Button'
import { ThemeToggle } from '@arclux/arc-ui-react/ThemeToggle'
import { Overview } from './pages/Overview'
import { Data } from './pages/Data'
import { Eda } from './pages/Eda'
import { Methodology } from './pages/Methodology'
import { System } from './pages/System'
import { Results } from './pages/Results'
import { AlertReplay } from './pages/AlertReplay'
import { Limitations } from './pages/Limitations'

// Pages in reading order, grouped as the sidebar shows them
const PAGES = [
  { path: 'overview', title: 'Overview', group: 'Story', Component: Overview },
  { path: 'data', title: 'Data', group: 'Story', Component: Data },
  { path: 'eda', title: 'Exploratory analysis', group: 'Story', Component: Eda },
  { path: 'method', title: 'Methodology', group: 'Method', Component: Methodology },
  { path: 'system', title: 'System and models', group: 'Method', Component: System },
  { path: 'results', title: 'Results', group: 'Evidence', Component: Results },
  { path: 'replay', title: 'Alert replay', group: 'Evidence', Component: AlertReplay },
  { path: 'limits', title: 'Limitations', group: 'Evidence', Component: Limitations },
]
const GROUPS = ['Story', 'Method', 'Evidence']

// Index of the page named by the URL hash (#/results), first page otherwise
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

  // A new page starts at its top
  useEffect(() => { window.scrollTo(0, 0) }, [index])

  // Presentation mode: arrows move between pages; P toggles; Escape leaves. Keys typed in fields are ignored.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, textarea, arc-select')) return
      const go = (i: number) => { window.location.hash = `#/${PAGES[Math.max(0, Math.min(PAGES.length - 1, i))].path}` }
      if (e.key === 'p' || e.key === 'P') setPresent((v) => !v)
      else if (e.key === 'Escape') setPresent(false)
      else if (present && (e.key === 'ArrowRight' || e.key === 'PageDown')) go(index + 1)
      else if (present && (e.key === 'ArrowLeft' || e.key === 'PageUp')) go(index - 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, present])

  const { Component, title, path } = PAGES[index]
  const page = (
    <main className={present ? 'page present' : 'page'}>
      <Component />
      {present && (
        <footer className="present-footer">
          <span>{String(index + 1).padStart(2, '0')} / {String(PAGES.length).padStart(2, '0')} · {title}</span>
          <span>← → move · Esc leave</span>
        </footer>
      )}
    </main>
  )
  if (present) return page

  return (
    <AppShell>
      <TopBar slot="topbar" heading="EarlyMule TG" homeHref="#/overview">
        <span slot="subtitle" className="topbar-sub">Early detection of money mule accounts</span>
        <div slot="actions" className="topbar-actions">
          <Button variant="ghost" size="sm" href="https://github.com/Verzol/earlymule-tg">Source</Button>
          <Button variant="secondary" size="sm" onClick={() => setPresent(true)}>Present</Button>
          <ThemeToggle size="sm" />
        </div>
      </TopBar>
      <Sidebar slot="sidebar" active={`#/${path}`} glow label="Pages">
        {GROUPS.map((g) => (
          <SidebarSection key={g} heading={g}>
            {PAGES.filter((p) => p.group === g).map((p) => (
              <SidebarLink key={p.path} href={`#/${p.path}`} active={p.path === path}>{p.title}</SidebarLink>
            ))}
          </SidebarSection>
        ))}
      </Sidebar>
      {page}
    </AppShell>
  )
}
