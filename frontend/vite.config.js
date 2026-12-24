import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The React dev server runs on port 5173 (the backend allows this port in CORS).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
})
