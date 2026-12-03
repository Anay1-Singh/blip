import { defineConfig, loadEnv } from 'vite';
import { API_PREFIX, isAllowedApiRequest } from './src/routes.js';

function guardApiRequests(request, response, next) {
  const path = request.url;
  if (!path || !/^\/api(?:[/?]|$)/.test(path)) {
    next();
    return;
  }
  const url = new URL(path, 'http://localhost');
  if (path === url.pathname + url.search && isAllowedApiRequest(request.method, url.pathname, url.search)) {
    next();
    return;
  }
  response.writeHead(404, { 'Content-Type': 'application/json' });
  response.end(JSON.stringify({ code: 'route_not_allowed', message: 'This API route is not used by the dashboard.' }));
}

export default defineConfig(({ mode }) => {
  const { BLIP_API_BASE_URL = 'http://127.0.0.1:8000' } = loadEnv(mode, process.cwd(), 'BLIP_');
  const proxy = {
    [`^${API_PREFIX}/`]: {
      target: BLIP_API_BASE_URL,
      rewrite: (path) => path.slice(API_PREFIX.length),
    },
  };
  const addGuard = (server) => {
    server.middlewares.use(guardApiRequests);
  };

  return {
    plugins: [{ name: 'blip-api-routes', configureServer: addGuard, configurePreviewServer: addGuard }],
    define: { __BLIP_API_HOST__: JSON.stringify(new URL(BLIP_API_BASE_URL).host) },
    server: { host: '127.0.0.1', strictPort: true, proxy },
    preview: { host: '127.0.0.1', strictPort: true, proxy },
  };
});
