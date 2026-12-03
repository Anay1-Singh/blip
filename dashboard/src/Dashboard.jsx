import React, { lazy, Suspense, useEffect, useState } from 'react';
import { api, ApiUnavailable } from './api.js';
import {
  alertEvents, controlMessage, countLabel, evaluationGroups, evaluationMethods,
  lagLabel, metricLabel, metricNames, SCORE_PLOT_MAX, timestampLabel,
} from './view.js';

const unavailableText = 'API unreachable. Check that the local Blip API is running.';
const ScoreChart = lazy(() => import('./ScoreChart.jsx'));

function usePoll(load, frequency) {
  const [snapshot, setSnapshot] = useState({ state: 'loading' });
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let pending = false;
    async function poll() {
      if (pending || controller.signal.aborted) return;
      pending = true;
      try {
        const data = await load(controller.signal);
        if (!controller.signal.aborted) setSnapshot({ state: 'ready', data });
      } catch (error) {
        if (!controller.signal.aborted) {
          setSnapshot({ state: error instanceof ApiUnavailable ? 'offline' : 'error', message: error.message });
        }
      } finally {
        pending = false;
      }
    }
    poll();
    const timer = setInterval(poll, frequency);
    return () => {
      clearInterval(timer);
      controller.abort();
    };
  }, [load, frequency, revision]);

  return [snapshot, () => setRevision((current) => current + 1)];
}

function Panel({ id, title, subtitle, accessory, snapshot, offline, children }) {
  const message = offline ? unavailableText
    : snapshot.state === 'loading' ? 'Loading from the Blip API…'
      : snapshot.state === 'error' ? snapshot.message : null;

  return (
    <section id={id} className={`panel panel-${id}`} aria-labelledby={`${id}-title`}>
      <header className="panel-heading">
        <div>
          <h2 id={`${id}-title`}>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {!message && accessory}
      </header>
      {message
        ? <div className={`panel-message${snapshot.state === 'loading' && !offline ? ' loading' : ''}`} role="status">{message}</div>
        : children(snapshot.data)}
    </section>
  );
}

function Status({ tone, children }) {
  return <span className={`status status-${tone}`}><span className="status-dot" aria-hidden="true" />{children}</span>;
}

function LiveStream({ scores, threshold }) {
  if (!scores.length) return <div className="panel-message empty" role="status">No scores yet. Start the producer to stream events.</div>;
  const latest = scores.at(-1);
  const alerts = alertEvents(scores);
  return (
    <>
      <dl className="latest-event">
        <div>
          <dt>Latest score</dt>
          <dd>{metricLabel(latest.score)}{latest.alert === true && <span className="latest-alert">Alert</span>}</dd>
        </div>
        <div><dt>Latest sequence</dt><dd>{countLabel(latest.sequence)}</dd></div>
        <div><dt>Event timestamp</dt><dd><time dateTime={latest.timestamp}>{timestampLabel(latest.timestamp)}</time></dd></div>
      </dl>
      <div className="plot-meta">
        <span><i className="legend-score" />Score</span>
        <span><i className="legend-threshold" />p99 threshold <strong>{threshold == null ? 'Unavailable' : threshold.toFixed(9)}</strong></span>
        <span><i className="legend-alert" />Alerts in view <strong>{countLabel(alerts.length)}</strong></span>
        <span><i className="legend-clipped" />Clipped above {SCORE_PLOT_MAX}</span>
      </div>
      <Suspense fallback={<div className="score-chart chart-loading" role="status">Loading chart…</div>}>
        <ScoreChart scores={scores} threshold={threshold} />
      </Suspense>
    </>
  );
}

function DriftStatus({ drift }) {
  return (
    <>
      <div className="drift-state">
        <Status tone={drift.alarm_active ? 'alarm' : 'ok'}>{drift.alarm_active ? 'Alarm active' : 'No active alarm'}</Status>
        <span className="flag-count"><strong>{countLabel(drift.consecutive_flags)}</strong> consecutive flags</span>
      </div>
      <dl className="drift-times">
        <div>
          <dt>Alarm raised at</dt>
          <dd>{drift.alarm_time == null ? 'No alarm raised' : timestampLabel(drift.alarm_time)}</dd>
          <dd className="field-note">Fixed when the streak reaches K.</dd>
        </div>
        <div>
          <dt>Last flagged at</dt>
          <dd>{drift.last_flagged_time == null ? 'No flags yet' : timestampLabel(drift.last_flagged_time)}</dd>
          <dd className="field-note">Advances with each flagged evaluation.</dd>
        </div>
      </dl>
      <dl className="settings">
        <div><dt>Window</dt><dd>{countLabel(drift.settings.window)} events</dd></div>
        <div><dt>K · flags</dt><dd>{drift.settings.consecutive}</dd></div>
        <div><dt>Alpha</dt><dd>{drift.settings.alpha}</dd></div>
      </dl>
    </>
  );
}

function ProducerControls({ stream, action, busy, feedback }) {
  const running = stream.state === 'running';
  return (
    <>
      <div className="producer-row">
        <Status tone={running ? 'ok' : 'idle'}>{running ? 'Running' : 'Stopped'}</Status>
        <div className="buttons">
          <button type="button" className="primary" disabled={busy || running} onClick={() => action('start')}>Start</button>
          <button type="button" disabled={busy || !running} onClick={() => action('stop')}>Stop</button>
        </div>
      </div>
      <dl className="producer-metrics">
        <div><dt>Events produced</dt><dd>{countLabel(stream.events_produced)}</dd></div>
        <div><dt>Consumer lag · sampled</dt><dd>{lagLabel(stream.consumer_lag)}</dd></div>
      </dl>
      {feedback && <p className="control-feedback" role="status">{feedback}</p>}
    </>
  );
}

export function EvaluationTable({ evaluation }) {
  return (
    <>
      <div className="table-scroll">
        <table className="evaluation-table">
          <caption>
            Held-out test split, {countLabel(evaluation.test_events)} events.{' '}
            {evaluation.test_split_scored_once_per_operating_point && 'Each operating point was scored once. '}
            Per-type rows compare that anomaly type against all normal test events.
          </caption>
          <thead>
            <tr><th scope="col" rowSpan="2">Event type</th>
              {evaluationMethods.map(([key, label]) => <th key={key} colSpan="4" scope="colgroup" className="method">{label}</th>)}
            </tr>
            <tr>{evaluationMethods.flatMap(([key]) => metricNames.map(([metric, label], i) => (
              <th scope="col" key={`${key}-${metric}`} className={i === 0 ? 'method-start' : undefined}>{label}</th>
            )))}</tr>
          </thead>
          <tbody>{evaluationGroups.map(([group, label]) => (
            <tr key={group}>
              <th scope="row">{label}</th>
              {evaluationMethods.flatMap(([method]) => metricNames.map(([metric], i) => {
                const value = evaluation[method].metrics[group][metric];
                return <td key={`${method}-${metric}`} className={`${i === 0 ? 'method-start ' : ''}${value == null ? 'not-available' : ''}`}>{metricLabel(value)}</td>;
              }))}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="table-note">The held-out test split contains no level-shift events.</p>
    </>
  );
}

function Benchmarks({ benchmarks }) {
  return (
    <div className="table-scroll">
      <table className="benchmark-table">
        <caption>Laptop benchmark, Windows 11, Intel Core i3-1115G4, Redis {benchmarks.redis_version} on loopback, persistence disabled. Latencies are a lower bound for networked deployments.</caption>
        <thead>
          <tr><th scope="col" rowSpan="2">Target producer rate</th><th scope="colgroup" colSpan="3" className="method">Detection latency · ms</th><th scope="colgroup" colSpan="2" className="method">Throughput · per second</th></tr>
          <tr><th scope="col" className="method-start">p50</th><th scope="col">p95</th><th scope="col">p99</th><th scope="col" className="method-start">Events produced</th><th scope="col">Consumer scores</th></tr>
        </thead>
        <tbody>{benchmarks.runs.map((run) => (
          <tr key={run.target_events_per_second ?? 'unthrottled'}>
            <th scope="row">{run.target_events_per_second == null ? 'Unthrottled' : `${countLabel(run.target_events_per_second)} events/sec`}</th>
            <td className="method-start">{run.latency_p50_ms.toFixed(3)}</td>
            <td>{run.latency_p95_ms.toFixed(3)}</td>
            <td>{run.latency_p99_ms.toFixed(3)}</td>
            <td className="method-start">{countLabel(run.producer_events_per_second)}</td>
            <td>{countLabel(run.consumer_scores_per_second)}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function DashboardView({ snapshots, action, busy = false, feedback = '', controlOffline = false }) {
  const { scores, drift, stream, evaluation, benchmarks } = snapshots;
  const states = Object.values(snapshots).map(({ state }) => state);
  const offline = controlOffline || states.includes('offline');
  const loading = states.every((state) => state === 'loading');
  const threshold = evaluation.data?.p99.threshold ?? null;
  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <a href="#top" className="wordmark"><img className="brand-mark" src="/blip-mark.png" alt="" width="49" height="49" />Blip</a>
          <nav aria-label="Dashboard sections"><a href="#live">Live stream</a><a href="#evaluation">Evaluation</a><a href="#benchmarks">Benchmarks</a></nav>
          <div className="connection"><Status tone={offline ? 'alarm' : loading ? 'idle' : 'ok'}>{offline ? 'API unreachable' : loading ? 'Connecting' : 'API connected'}</Status><span className="api-address">{__BLIP_API_HOST__}</span></div>
        </div>
      </header>
      <main className="dashboard" id="top">
        <header className="page-heading">
          <h1>Stream monitor</h1>
        </header>
        <div className="monitor-grid">
          <Panel id="live" title="Live stream" subtitle="Most recent 300 scores" accessory={<span className="refresh-label">Refreshes every 2s</span>} snapshot={scores} offline={offline}>
            {(data) => <LiveStream scores={data} threshold={threshold} />}
          </Panel>
          <div className="monitor-side">
            <Panel id="drift" title="Drift status" subtitle="Input and score distribution" accessory={<span className="refresh-label">Every 5s</span>} snapshot={drift} offline={offline}>
              {(data) => <DriftStatus drift={data} />}
            </Panel>
            <Panel id="producer" title="Simulator producer" snapshot={stream} offline={offline}>
              {(data) => <ProducerControls stream={data} action={action} busy={busy} feedback={feedback} />}
            </Panel>
          </div>
        </div>
        <Panel id="evaluation" title="Evaluation comparison" subtitle="Endpoint-label metrics" snapshot={evaluation} offline={offline}>
          {(data) => <EvaluationTable evaluation={data} />}
        </Panel>
        <Panel id="benchmarks" title="Streaming benchmarks" snapshot={benchmarks} offline={offline}>
          {(data) => <Benchmarks benchmarks={data} />}
        </Panel>
      </main>
    </>
  );
}

export function Dashboard() {
  const [scores] = usePoll(api.scores, 2000);
  const [stream, refreshStream] = usePoll(api.stream, 2000);
  const [drift] = usePoll(api.drift, 5000);
  const [evaluation] = usePoll(api.evaluation, 5000);
  const [benchmarks] = usePoll(api.benchmarks, 5000);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState('');
  const [failedStream, setFailedStream] = useState(null);

  async function action(operation) {
    setBusy(true);
    setFeedback('');
    try {
      await api[operation]();
      setFeedback(operation === 'start' ? 'Producer started.' : 'Producer stopped.');
    } catch (error) {
      if (error instanceof ApiUnavailable) setFailedStream(stream);
      setFeedback(controlMessage(error));
    } finally {
      refreshStream();
      setBusy(false);
    }
  }

  return <DashboardView snapshots={{ scores, stream, drift, evaluation, benchmarks }} action={action}
    busy={busy} feedback={feedback} controlOffline={failedStream === stream} />;
}
