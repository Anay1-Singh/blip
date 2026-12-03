const countFormat = new Intl.NumberFormat('en-US');
const timeFormat = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'UTC', day: '2-digit', month: 'short', year: 'numeric',
  hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
});

export const SCORE_PLOT_MAX = 4;
export const metricNames = [['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1'], ['roc_auc', 'ROC-AUC']];
export const evaluationMethods = [['p99', 'Autoencoder · p99'], ['precision_70', 'Autoencoder · precision-70'], ['z_score', 'Z-score baseline']];
export const evaluationGroups = [['overall', 'Overall'], ['spike', 'Spike'], ['correlation_break', 'Correlation break'], ['level_shift', 'Level shift']];

export function alertEvents(scores) {
  return scores.filter(({ alert }) => alert === true);
}

export function countLabel(value) {
  return value == null ? 'Unavailable' : countFormat.format(value);
}

export function lagLabel(value) {
  if (value === 0) return '0 events · consumer running';
  return value == null ? 'unavailable (consumer not running)' : `${countLabel(value)} ${value === 1 ? 'event' : 'events'}`;
}

export function metricLabel(value) {
  return value == null ? 'N/A' : value.toFixed(4);
}

export function timestampLabel(value) {
  return value == null ? 'Not recorded' : `${timeFormat.format(new Date(value))} UTC`;
}

export function controlMessage(error) {
  return error.status === 409 ? 'A producer is already running' : error.message;
}
