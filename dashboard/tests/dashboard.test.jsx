import React from 'react';
import { readFileSync } from 'node:fs';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, expect, test, vi } from 'vitest';
import { api, ApiUnavailable } from '../src/api.js';
import { DashboardView, EvaluationTable } from '../src/Dashboard.jsx';
import { isAllowedApiRequest } from '../src/routes.js';
import { alertEvents, controlMessage, lagLabel, metricLabel } from '../src/view.js';

const evaluation = JSON.parse(readFileSync(new URL('../../api/data/evaluation.json', import.meta.url), 'utf8'));
const ready = (data) => ({ state: 'ready', data });

afterEach(() => vi.unstubAllGlobals());

test('alert markers come only from true alert flags', () => {
  const events = [{ sequence: 6, score: 99, alert: false }, { sequence: 7, score: 0.1, alert: true }];
  expect(alertEvents(events)).toEqual([events[1]]);
});

test('the live summary uses the saved cutoff and each score’s supplied flag', () => {
  const timestamp = '2025-01-01T18:12:00Z';
  const scores = [
    { sequence: 1091, timestamp, score: 64.4477, alert: false },
    { sequence: 1092, timestamp, score: 1.7616, alert: true },
  ];
  const html = renderToStaticMarkup(<DashboardView snapshots={{
    scores: ready(scores), evaluation: ready(evaluation),
    drift: { state: 'loading' }, stream: { state: 'loading' }, benchmarks: { state: 'loading' },
  }} />);
  expect(html).toContain('p99 threshold <strong>0.978488088</strong>');
  expect(html).toContain('Alerts in view <strong>1</strong>');
  expect(html).toContain('1.7616<span class="latest-alert">Alert</span>');
});

test('drift status explains absent timestamps', () => {
  const html = renderToStaticMarkup(<DashboardView snapshots={{
    drift: ready({ alarm_active: false, alarm_time: null, last_flagged_time: null,
      consecutive_flags: 0, settings: { window: 1440, consecutive: 3, alpha: 0.01 } }),
    scores: { state: 'loading' }, stream: { state: 'loading' },
    evaluation: { state: 'loading' }, benchmarks: { state: 'loading' },
  }} />);
  expect(html).toContain('<dt>Alarm raised at</dt><dd>No alarm raised</dd>');
  expect(html).toContain('<dt>Last flagged at</dt><dd>No flags yet</dd>');
});

test('null consumer lag renders as unavailable even when the producer is stopped', () => {
  expect(lagLabel(null)).toBe('unavailable (consumer not running)');
  expect(lagLabel(0)).toBe('0 events · consumer running');
  expect(lagLabel(1)).toBe('1 event');
  const html = renderToStaticMarkup(<DashboardView snapshots={{
    scores: ready([]), stream: ready({ state: 'stopped', events_produced: 0, consumer_lag: null }),
    drift: { state: 'loading' }, evaluation: { state: 'loading' }, benchmarks: { state: 'loading' },
  }} />);
  expect(html).toContain('<dt>Consumer lag · sampled</dt><dd>unavailable (consumer not running)</dd>');
});

test('a 409 API response renders as a producer-running status message', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => Response.json({ message: 'Conflict' }, { status: 409 })));
  const feedback = await api.start().catch(controlMessage);
  const html = renderToStaticMarkup(<DashboardView feedback={feedback} snapshots={{
    scores: ready([]), stream: ready({ state: 'running', events_produced: 12, consumer_lag: 0 }),
    drift: { state: 'loading' }, evaluation: { state: 'loading' }, benchmarks: { state: 'loading' },
  }} />);
  expect(html).toContain('<p class="control-feedback" role="status">A producer is already running</p>');
  expect(html).toContain('0 events · consumer running');
});

test('level-shift metrics render N/A for all three methods', () => {
  expect(metricLabel(null)).toBe('N/A');
  const html = renderToStaticMarkup(<EvaluationTable evaluation={evaluation} />);
  expect(html.match(/>N\/A<\/td>/g)).toHaveLength(12);
  expect(html).toContain('The held-out test split contains no level-shift events.');
  for (const f1 of ['0.5208', '0.6000', '0.8000']) expect(html).toContain(f1);
});

test('the dashboard client can fetch only its documented API routes', async () => {
  const fetch = vi.fn(async () => new Response('{}', { headers: { 'Content-Type': 'application/json' } }));
  vi.stubGlobal('fetch', fetch);
  await Promise.all(Object.values(api).map((request) => request()));
  expect(fetch.mock.calls.map(([url, options]) => `${options.method} ${url}`)).toEqual([
    'GET /api/scores/recent?limit=300', 'GET /api/drift/status', 'GET /api/evaluation/results',
    'GET /api/benchmarks', 'GET /api/stream/status', 'POST /api/stream/start', 'POST /api/stream/stop',
  ]);
  for (const [url, options] of fetch.mock.calls) {
    const { pathname, search } = new URL(url, 'http://127.0.0.1:5173');
    expect(isAllowedApiRequest(options.method, pathname, search)).toBe(true);
    expect(options.redirect).toBe('error');
  }
  expect(isAllowedApiRequest('GET', '/api/heldout/events', '')).toBe(false);
  expect(isAllowedApiRequest('GET', '/api/stream/start', '')).toBe(false);
  expect(isAllowedApiRequest('GET', '/api/scores/recent', '?limit=10000')).toBe(false);
});

test('a failed proxy response hides stale data and shows an unreachable message in every panel', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response('Proxy connection refused', { status: 500 })));
  await expect(api.scores()).rejects.toBeInstanceOf(ApiUnavailable);
  const html = renderToStaticMarkup(<DashboardView snapshots={{
    scores: { state: 'offline' }, drift: ready({ alarm_active: true }),
    stream: ready({ state: 'running', events_produced: 987, consumer_lag: 42 }),
    evaluation: ready(evaluation), benchmarks: ready({ runs: [] }),
  }} />);
  expect(html.match(/API unreachable\. Check that the local Blip API is running\./g)).toHaveLength(5);
  for (const hidden of ['score-chart', 'drift-times', 'producer-metrics', 'evaluation-table', 'benchmark-table']) {
    expect(html).not.toContain(hidden);
  }
  expect(html).not.toContain('987');
  expect(html).not.toContain('0.5208');
});
