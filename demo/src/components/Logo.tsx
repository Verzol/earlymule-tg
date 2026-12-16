// EarlyMule TG logo: two inflows meet at an account and stop at a bar, i.e. caught before the money moves on

// Square mark; also used as the favicon (public/favicon.svg)
export function LogoMark({ size = 32 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" role="img" aria-label="EarlyMule TG" className="logo-mark">
      <rect width="32" height="32" rx="8" fill="var(--accent-primary, #0b5cff)" />
      <path d="M7 8.5 L15 16 M7 23.5 L15 16" stroke="#fff" strokeWidth="2.4" strokeLinecap="round" />
      <circle cx="16.5" cy="16" r="3.8" fill="#f59e0b" stroke="#fff" strokeWidth="1.6" />
      <path d="M24 9.5 V22.5" stroke="#fff" strokeWidth="2.8" strokeLinecap="round" />
    </svg>
  )
}

// Mark with the name; the name hides when the sidebar is collapsed
export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <span className="logo">
      <LogoMark />
      {!compact && <span className="logo-word">EarlyMule<span className="logo-tg">TG</span></span>}
    </span>
  )
}
