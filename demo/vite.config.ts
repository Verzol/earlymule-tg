// Vite config of the demo site; relative base so the build works on GitHub Pages and from a local folder
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  base: './',
  plugins: [react()],
})
