// Entry point: ARC UI tokens, the portal fonts, then the app
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@arclux/arc-ui/base.css'
import '@fontsource/host-grotesk/400.css'
import '@fontsource/host-grotesk/500.css'
import '@fontsource/host-grotesk/700.css'
import '@fontsource/tomorrow/500.css'
import '@fontsource/tomorrow/600.css'
import '@fontsource/jetbrains-mono/400.css'
import '@fontsource/source-serif-4/400.css'
import '@fontsource/source-serif-4/400-italic.css'
import './index.css'
import App from './App.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
