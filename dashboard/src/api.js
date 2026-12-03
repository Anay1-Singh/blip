import { API_PREFIX, routes } from './routes.js';

export class ApiUnavailable extends Error {
  constructor() {
    super('API unreachable. Check that the local Blip API is running.');
  }
}

export class ApiResponseError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function request(route, signal) {
  const timeout = AbortSignal.timeout(5000);
  let response;
  let body;
  try {
    response = await fetch(`${API_PREFIX}${route.path}${route.query ?? ''}`, {
      method: route.method,
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      headers: { Accept: 'application/json' },
      redirect: 'error',
      cache: 'no-store',
    });
    body = await response.json();
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new ApiUnavailable();
  }
  if (!response.ok) {
    if (!body?.message) throw new ApiUnavailable();
    throw new ApiResponseError(response.status, body.message);
  }
  return body;
}

export const api = Object.freeze(Object.fromEntries(
  Object.entries(routes).map(([name, route]) => [name, (signal) => request(route, signal)]),
));
