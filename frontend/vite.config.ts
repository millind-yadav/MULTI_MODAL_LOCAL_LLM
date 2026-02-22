import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        // strip /api prefix before forwarding to FastAPI
        // e.g. /api/sessions → http://localhost:8000/sessions
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
});
