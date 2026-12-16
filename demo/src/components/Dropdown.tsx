// The one dropdown control of the site (custom popup, no native <select>)
import { useEffect, useRef, useState } from 'react'

type Option<T extends string> = { key: T; label: string }

export function Dropdown<T extends string>(props: {
  label: string
  value: T
  options: Option<T>[]
  onChange: (v: T) => void
}) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  // Close when a click lands outside the control
  useEffect(() => {
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false)
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])
  const current = props.options.find((o) => o.key === props.value)
  return (
    <div className="dropdown" ref={ref}>
      <span className="dropdown-label">{props.label}</span>
      <button className="dropdown-button" onClick={() => setOpen(!open)} aria-expanded={open}>
        {current?.label} <span className="caret">▾</span>
      </button>
      {open && (
        <ul className="dropdown-menu" role="listbox">
          {props.options.map((o) => (
            <li key={o.key} role="option" aria-selected={o.key === props.value}
                className={o.key === props.value ? 'selected' : ''}
                onClick={() => { props.onChange(o.key); setOpen(false) }}>
              {o.label}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
