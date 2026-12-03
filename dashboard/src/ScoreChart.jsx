import React from 'react';
import { Area, AreaChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { countLabel, metricLabel, SCORE_PLOT_MAX, timestampLabel } from './view.js';

function ScoreDot({ cx, cy, payload }) {
  if (!payload || !Number.isFinite(cx) || !Number.isFinite(cy)) return null;
  const isAlert = payload.alert === true;
  if (payload.score > SCORE_PLOT_MAX) {
    return <path className={isAlert ? 'score-clipped-dot score-alert-dot' : 'score-clipped-dot'}
      d={`M ${cx} ${cy} l -5 8 h 10 Z`} fill={isAlert ? 'var(--plot-alert)' : 'var(--plot-trace)'} />;
  }
  return isAlert
    ? <circle className="score-alert-dot" cx={cx} cy={cy} r="3.7" fill="var(--plot-alert)" stroke="var(--plot-surface)" strokeWidth="1.2" />
    : null;
}

function ScoreTooltip({ active, payload }) {
  const event = active ? payload?.[0]?.payload : null;
  if (!event) return null;
  return (
    <div className="chart-tooltip">
      <strong>Sequence {countLabel(event.sequence)}</strong>
      <span>{timestampLabel(event.timestamp)}</span>
      <span>Score {metricLabel(event.score)}{event.alert ? ' · Alert' : ''}</span>
      {event.score > SCORE_PLOT_MAX && <span>Clipped at {SCORE_PLOT_MAX} on chart</span>}
    </div>
  );
}

export default function ScoreChart({ scores, threshold }) {
  return (
    <div className="score-chart" role="img" aria-label={`Event scores by sequence, with alerts and p99 threshold. Scores above ${SCORE_PLOT_MAX} appear as triangles at the top of the chart.`}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={scores} margin={{ top: 12, right: 30, bottom: 22, left: 1 }}>
          <CartesianGrid vertical={false} stroke="var(--plot-rule)" />
          <XAxis dataKey="sequence" tickLine={false} axisLine={{ stroke: 'var(--plot-rule)' }} minTickGap={34}
            tickMargin={9} tick={{ fill: 'var(--plot-muted)', fontSize: 11 }} tickFormatter={countLabel}
            label={{ value: 'Event sequence', position: 'insideBottom', offset: -17, fill: 'var(--plot-muted)', fontSize: 12 }} />
          <YAxis domain={[0, SCORE_PLOT_MAX]} allowDataOverflow width={49} tickLine={false} axisLine={false}
            tickMargin={8} tick={{ fill: 'var(--plot-muted)', fontSize: 11 }}
            label={{ value: 'Score', position: 'insideLeft', angle: -90, fill: 'var(--plot-muted)', fontSize: 12 }} />
          <Tooltip content={<ScoreTooltip />} cursor={{ stroke: 'var(--plot-muted)', strokeDasharray: '3 4' }} isAnimationActive={false} />
          {threshold != null && <ReferenceLine y={threshold} stroke="var(--plot-alert)" strokeWidth={1.4} strokeDasharray="5 5" />}
          <Area dataKey={(event) => Math.min(event.score, SCORE_PLOT_MAX)} type="linear" stroke="var(--plot-trace)" strokeWidth={1.65} fill="var(--plot-trace)" fillOpacity={0.1}
            isAnimationActive={false} dot={<ScoreDot />} activeDot={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
