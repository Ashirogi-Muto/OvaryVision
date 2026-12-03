import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const apiProxy = {
  '/api': {
    target: 'http://127.0.0.1:8100',
    changeOrigin: true,
    timeout: 180000,
    proxyTimeout: 180000,
  },
};

const allowedHosts = [
  'prototype.ashi.studio',
  '161.118.168.100',
  '172.17.0.1',
  'localhost',
  '127.0.0.1',
];

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5174,
    strictPort: true,
    allowedHosts,
    proxy: apiProxy,
  },
  preview: {
    host: '0.0.0.0',
    port: 5174,
    strictPort: true,
    allowedHosts,
    proxy: apiProxy,
  },
});
