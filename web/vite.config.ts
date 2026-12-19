import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    host: '127.0.0.1',
    // Preserve the browser's Host so the API can validate the request Origin.
    proxy: { '/api': { target: 'http://127.0.0.1:8766', changeOrigin: false } },
  },
})
