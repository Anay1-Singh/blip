import { API_PREFIX, routes } from '../dashboard/src/routes.js';

// Match the raw method, path and query just as the Vite proxy does.
const escapeRegex = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const rules = Object.values(routes).map(({ method, path, query = '' }) => {
  const destination = path + query;
  return `    ~^${method}:${escapeRegex(API_PREFIX + destination)}$ "${destination}";`;
});
process.stdout.write([
  'map "$request_method:$request_uri" $blip_api_path {',
  '    default "";',
  ...rules,
  '}',
  '',
].join('\n'));
