export const API_PREFIX = '/api';

export const routes = Object.freeze({
  scores: Object.freeze({ method: 'GET', path: '/scores/recent', query: '?limit=300' }),
  drift: Object.freeze({ method: 'GET', path: '/drift/status' }),
  evaluation: Object.freeze({ method: 'GET', path: '/evaluation/results' }),
  benchmarks: Object.freeze({ method: 'GET', path: '/benchmarks' }),
  stream: Object.freeze({ method: 'GET', path: '/stream/status' }),
  start: Object.freeze({ method: 'POST', path: '/stream/start' }),
  stop: Object.freeze({ method: 'POST', path: '/stream/stop' }),
});

export function isAllowedApiRequest(method, pathname, search) {
  return Object.values(routes).some((route) => (
    method === route.method && pathname === API_PREFIX + route.path && search === (route.query ?? '')
  ));
}
