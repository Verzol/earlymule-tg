// Entry point: ARC UI tokens and Lucide icons, the portal fonts, then the app
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@arclux/arc-ui/base.css'
import '@arclux/arc-ui-icons/lucide'
import '@fontsource/inter/400.css'
import '@fontsource/inter/500.css'
import '@fontsource/inter/600.css'
import '@fontsource/inter/700.css'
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
