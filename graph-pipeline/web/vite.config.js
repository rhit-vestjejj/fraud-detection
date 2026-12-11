import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

/**
 * If you tunnel to a different local port (e.g., 85173),
 * set hmr.clientPort to that local port to keep HMR happy.
 * Example:
 * server: { host: true, port: 5173, hmr: { clientPort: 85173 } }
 */
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,           // 0.0.0.0
    port: 5173,
    hmr: { clientPort: 5173 }
  }
})
