# Blip

Blip is a real-time anomaly and drift monitor for simulated event streams.
A frozen PyTorch predictor scores each event from its recent history. A Redis
Streams consumer runs the predictor and drift checks, FastAPI serves the
live and saved results, and a React dashboard shows scores and alerts.

## Run the demo

With Docker and Compose installed, run this from the repository root.

```sh
docker compose up --build -d --wait
```

Open the [dashboard](http://127.0.0.1:5173/) and click **Start**. The saved
evaluation and benchmark tables load before the stream begins. Use **Stop**
to end the run and `docker compose down` to shut down the stack.

## Architecture

```mermaid
flowchart LR
    UI[React dashboard] <-->|HTTP| API[FastAPI]
    API -->|Start or stop| Producer[Simulator producer]
    Producer -->|Events| Input[Redis input stream]
    Input --> Consumer[PyTorch scorer and KS drift checks]
    Consumer --> Output[Redis scores and drift state]
    Output --> API
    Output -. Drift alarm .-> Gate[Optional retraining gate]
```

## Headline results

| Measurement | Result |
| --- | --- |
| Overall test F1 | Autoencoder p99 **0.5208**, autoencoder precision-70 **0.6000**, z-score baseline **0.8000** |
| Correlation-break ROC-AUC | Autoencoder **0.9531**, z-score baseline **0.9435** |
| Drift replay | **66 events** median delay and **zero false alarms** across three no-shift controls |
| Streaming at a 1,000 events/s target | **1,005 scores/s** and **6.169 ms p95** detection latency on a Windows laptop with Redis on loopback |
| Container verification | **45 Python tests** and **8 dashboard tests** passed |

The anomaly figures use the same 1,956 held-out events. See the
[saved evaluation](api/data/evaluation.json),
[saved benchmarks](api/data/benchmarks.json), and
[Docker measurements](#measured-startup) for the full results and setup.

## Demo and screenshots

[Watch the 46-second demo](docs/demo/blip-demo.webm?raw=true) to see Compose
start the stack, the producer stream events, and alerts appear in the chart.

![Blip dashboard showing live scores, drift status, producer controls, evaluation, and benchmarks](docs/screenshots/dashboard-overview.png)

[View the live alert chart in detail](docs/screenshots/live-alerts.png).

## Development and experiment notes

Milestone 1 generates a labeled time series and evaluates a rolling z-score baseline.

## Run the simulator and baseline

From the project root, use Python 3.11 in a virtual environment.

```sh
python -m pip install ".[dev]"
python -m simulator.generate --length 10080 --anomaly-rate 0.02 --seed 42 --output events.csv
python -m baselines.rolling_zscore events.csv --window 60 --threshold 3.0 --output scored.csv
python -m pytest
python -m ruff check .
```

The simulator starts at `2025-01-01T00:00:00Z` and emits one event per minute. Both
features follow a shared daily cycle with Gaussian noise. Spikes raise both
features for one row, level shifts raise both for up to 30 consecutive rows, and
correlation breaks reverse the relationship between the features for the affected
row. The anomaly rate counts rows, and normal rows have `is_anomaly=False` and
`anomaly_type=normal`.

The baseline uses the preceding 60 events by default and takes the largest
absolute z-score across the features. The warm-up rows receive a score of zero.
Scores at or above the threshold count as detections. The report gives precision,
recall, and F1 overall and for each observed anomaly type against all normal rows.
The `--output` flag saves the events with their scores in `scored.csv`.

## Milestone 2 lagged per-event scorer

The lagged scorer uses preceding events to predict the two features of the
current event. It scores the sum of squared prediction errors in normalized
input space. Input means and population standard deviations are fitted on
training events. The score uses the two raw squared errors directly.

The five-event starting configuration maps 10 inputs through layers of sizes
32, 4, 32, and 10. A fixed mean across the five output pairs gives a two-value
prediction for the current event. The current event supplies the target. Its
features never enter the predictor for that event. For a lag of five, training,
early stopping, and p99 calibration use spans in which all six events are
normal. Each split builds its own context and the first five rows lack a
prediction. Comparisons use the original common support starting at row 61
of each scored split, where the baseline has a full 60-event history.

### Experiment protocol

All candidate runs use the same simulated series and chronological split.
Candidate training uses seed 42. Each table entry uses validation endpoints
with the same support as the z-score baseline. Each candidate's threshold is
the 99th percentile on all fully normal validation spans for that candidate.

Selection maximizes validation correlation-break ROC-AUC. An exact tie keeps
the earlier incumbent. The loop stops after six consecutive challengers fail
to improve that AUC. Test scoring takes place only after selection. The
selected configuration gets an exact
seed-42 replay and a seed-43 stability check on the same events. For the
second training seed, the predeclared tolerance is an absolute difference of
at most 0.05 in each of held-out overall F1 and correlation-break ROC-AUC.
The primary test report uses seed 42. Neither seed check enters selection.

### Validation experiment log

| Run | Hypothesis and change | Validation overall F1 | Validation correlation-break ROC-AUC | Outcome |
| ---: | --- | ---: | ---: | --- |
| 1 | Five-event lag may localize reconstruction error at the endpoint. Introduce the 5-lag, width-32, latent-4 predictor with 30 epochs and LR 0.001. | 0.362791 | 0.94447382 | Initial incumbent. P99 0.995583 on 1,801 spans. Best epoch 11. |
| 2 | Less history may reduce the influence of earlier events. Change lag from 5 to 3 relative to run 1. | 0.507937 | 0.95055526 | New incumbent. P99 1.038567 on 1,859 spans. Best epoch 25. |
| 3 | A single preceding observation may localize residuals more precisely. Change lag from 3 to 1 relative to run 2. | 0.722581 | 0.95097832 | New incumbent. P99 1.353737 on 1,920 spans. Best epoch 15. |
| 4 | Two observations may reduce noise while keeping the context short. Change lag from 1 to 2 relative to run 3. | 0.697143 | 0.96536224 | New incumbent. P99 1.145408 on 1,889 spans. Best epoch 21. |
| 5 | A four-event context may smooth prediction noise without the five-event lag. Change lag from 2 to 4 relative to run 4. | 0.625000 | 0.96673718 | New incumbent. P99 1.034573 on 1,829 spans. Best epoch 11. |
| 6 | A narrower network may generalize better on normal dynamics. Change hidden width from 32 to 16 relative to run 5. | 0.415842 | 0.94896880 | Incumbent retained. P99 1.073428 on 1,829 spans. Best epoch 25. |
| 7 | A wider network may model the normal joint dynamics more precisely. Change hidden width from 32 to 64 relative to run 5. | 0.450980 | 0.95679535 | Incumbent retained. P99 1.036996 on 1,829 spans. Best epoch 11. |
| 8 | A narrower latent layer may emphasize the shared feature signal. Change latent width from 4 to 2 relative to run 5. | 0.659459 | 0.96768905 | New incumbent. P99 1.011331 on 1,829 spans. Best epoch 24. |
| 9 | Smaller optimizer steps may improve the normal prediction fit. Change learning rate from 0.001 to 0.0005 relative to run 8. | 0.666667 | 0.96853517 | New incumbent. P99 1.030775 on 1,829 spans. Best epoch 24. |
| 10 | Larger optimizer steps may improve fit within the same epoch cap. Change learning rate from 0.0005 to 0.002 relative to run 9. | 0.662983 | 0.96705447 | Incumbent retained. P99 1.033692 on 1,829 spans. Best epoch 11. |
| 11 | More latent capacity may capture feature dynamics lost in the two-value bottleneck. Change latent width from 2 to 8 relative to run 9. | 0.518868 | 0.95404548 | Incumbent retained. P99 1.057007 on 1,829 spans. Best epoch 28. |
| 12 | Shorter context may work better with the selected bottleneck and learning rate. Change lag from 4 to 2 relative to run 9. | 0.697143 | 0.96737176 | Incumbent retained. P99 1.187167 on 1,889 spans. Best epoch 28. |
| 13 | Smaller steps may refine the residual ranking. Change learning rate from 0.0005 to 0.00025 relative to run 9. | 0.670391 | 0.96911687 | New incumbent. P99 1.035522 on 1,829 spans. Best epoch 30. |
| 14 | Best validation MSE arrived at the cap, so more epochs may improve ranking. Change max epochs from 30 to 45 relative to run 13. | 0.666667 | 0.96821787 | Incumbent retained. P99 1.029902 on 1,829 spans. Best epoch 45. |
| 15 | More recent observations may stabilize the prediction against noise. Change lag from 4 to 6 relative to run 13. | 0.760736 | 0.97345320 | New incumbent. P99 0.978488 on 1,774 spans. Best epoch 30. |
| 16 | One extra observation may make recent dynamics more stable. Change lag from 6 to 7 relative to run 15. | 0.726190 | 0.96964569 | Incumbent retained. P99 1.006363 on 1,748 spans. Best epoch 30. |
| 17 | A slightly shorter span may preserve responsiveness at the new setting. Change lag from 6 to 5 relative to run 15. | 0.401826 | 0.94759387 | Incumbent retained. P99 0.993554 on 1,801 spans. Best epoch 29. |
| 18 | An intermediate hidden width may improve the six-event prediction. Change hidden width from 32 to 48 relative to run 15. | 0.331915 | 0.93638287 | Incumbent retained. P99 0.951858 on 1,774 spans. Best epoch 30. |
| 19 | Smaller updates may improve the six-event residual ranking. Change learning rate from 0.00025 to 0.000125 relative to run 15. | 0.779221 | 0.97234268 | Incumbent retained. P99 1.363253 on 1,774 spans. Best epoch 30. |
| 20 | Faster updates may improve the six-event prediction within the same budget. Change learning rate from 0.00025 to 0.0005 relative to run 15. | 0.757764 | 0.97112639 | Incumbent retained. P99 0.961980 on 1,774 spans. Best epoch 30. |
| 21 | A third latent value may retain dynamics compressed by the two-value bottleneck. Change latent width from 2 to 3 relative to run 15. | 0.813333 | 0.96530936 | Incumbent retained. P99 1.105406 on 1,774 spans. Best epoch 30. |

### Frozen selection

Run 15 was selected on validation correlation-break ROC-AUC (0.97345320)
after runs 16 through 21 failed to improve it. Its validation endpoint F1
was 0.760736. Run 21 had the highest validation endpoint F1 at 0.813333.
The selection rule uses correlation-break ROC-AUC, so run 15 was frozen
before the held-out evaluation.

To reproduce the selected configuration from the repository root:

```sh
python -m models.lagged train --checkpoint lagged.pt --lag 6 --hidden 32 --latent 2 --epochs 30 --learning-rate 0.00025 --training-seed 42
python -m models.lagged validate --checkpoint lagged.pt
python -m models.lagged evaluate --checkpoint lagged.pt
```

### Held-out endpoint results

The frozen six-event model excludes the first six events of each split from
lagged prediction. The z-score baseline needs 60 prior events. The shared
test support is the original 1,956 events out of 2,016, with 1,927 normal
endpoints, 16 spikes, and 13 correlation breaks. The chronological test split
contains zero level shifts. All 67 level shifts occur in training (30) or
validation (37), so level-shift metrics are N/A. A separate held-out dataset
with level shifts is needed to measure them.

The fixed threshold was **0.978488088**, the 99th percentile of the scores
from **1,774 fully normal validation spans**. Each calibration span contains
six lagged events and the endpoint.

| Group | Lagged AE precision | Lagged AE recall | Lagged AE F1 | Lagged AE ROC-AUC | Z-score precision | Z-score recall | Z-score F1 | Z-score ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 0.3731 | 0.8621 | 0.5208 | 0.9790 | 0.8462 | 0.7586 | 0.8000 | 0.9747 |
| spike | 0.2759 | 1.0000 | 0.4324 | 1.0000 | 0.8000 | 1.0000 | 0.8889 | 1.0000 |
| correlation_break | 0.1765 | 0.6923 | 0.2812 | 0.9531 | 0.6000 | 0.4615 | 0.5217 | 0.9435 |
| level_shift | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

Correlation-break ROC-AUC rose from 0.6182 for the historical raw window
score to 0.9531, an increase of about 0.335 that exceeds the 0.02 criterion.
The endpoint F1 fell from 0.7607 in validation to 0.5208 on the shared test
rows. At the fixed validation threshold, the lagged scorer detected 25 of
29 anomalies and raised 42 false positives. The baseline detected 22 with
four false positives. With 25 true positives, the lagged scorer would need
at most eight false positives to reach F1 0.8000. Even with perfect recall,
it could afford only 14. The fixed cutoff flagged 20 fully normal test
spans and 22 normal endpoints with an earlier anomaly. Those false alerts
explain why this configuration could not match the baseline's F1 under the
fixed calibration rule. Two of the 42 false positives were within one event
of a true anomaly.

### Secondary validation-selected operating point

The primary p99 threshold of 0.978488088 stays the default because it can
be calibrated on verified-normal validation spans without positive examples.
The secondary threshold of 1.171487689 maximized recall at validation precision
of at least 0.70 across the 2,010 post-warm-up validation endpoints, with
measured precision 0.7176 and recall 0.9385.

| Group | Lagged AE precision | Lagged AE recall | Lagged AE F1 | Lagged AE ROC-AUC | Z-score precision | Z-score recall | Z-score F1 | Z-score ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 0.4706 | 0.8276 | 0.6000 | 0.9790 | 0.8462 | 0.7586 | 0.8000 | 0.9747 |
| spike | 0.3721 | 1.0000 | 0.5424 | 1.0000 | 0.8000 | 1.0000 | 0.8889 | 1.0000 |
| correlation_break | 0.2286 | 0.6154 | 0.3333 | 0.9531 | 0.6000 | 0.4615 | 0.5217 | 0.9435 |
| level_shift | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

| Operating point | Test true positives | Test false positives | False positives within one event of an anomaly |
| --- | ---: | ---: | ---: |
| Primary p99 | 25 | 42 | 2 |
| Secondary precision-70 | 24 | 27 | 2 |

```sh
python -m models.lagged validate --checkpoint lagged.pt --precision-70
python -m models.lagged evaluate --checkpoint lagged.pt --precision-70
```

### Supporting window-history diagnostic

This diagnostic uses the same alerts. A span is positive if any of its seven
events, including the endpoint, is anomalous.

| Label | Positive spans | Lagged AE alerts | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| contains anomaly in history | 188 | 67 | 0.7015 | 0.2500 |

### Reproducibility and stopping condition

The seed-42 replay reproduced all eight weight tensors, checkpoint metadata,
and 1,956 validation scores exactly on CPU with Python 3.11.18 and PyTorch
2.11.0+cpu. The selected weights and cutoff determine the held-out predictions.
Training seed 43 on the identical data gave test F1 0.561798 and correlation-break
ROC-AUC 0.950541. Absolute differences of 0.040964 and 0.002555 were within
the predeclared 0.05 tolerance for each metric.

The loop stopped after runs 16 through 21 failed to improve run 15's validation
correlation-break ROC-AUC. The frozen run exceeded the held-out AUC target
of 0.80. The held-out F1 target was missed, with the measured reason recorded
above. No challenger was scored on the held-out test set.

## Historical 60-event autoencoder

From the project root, after installing the dependencies, train and evaluate
the dense PyTorch autoencoder on CPU.

```sh
python -m models.train train --checkpoint autoencoder.pt
python -m models.train evaluate --checkpoint autoencoder.pt
```

Training generates 10,080 events at anomaly rate 0.02 with seed 42 by default.
It splits the series chronologically into 6,048 training, 2,016 validation,
and 2,016 test rows. The mean and population standard deviation for each
feature are fitted on the training rows and reused across all splits.

Each input is a 60-event window of `feature_a` and `feature_b` in chronological
row order, ending at the event being scored. Windows stay within a single
split. The autoencoder has ReLU hidden layers of sizes 64, 8, and 64 and a
linear 120-value output. It uses Adam at a learning rate of 0.001, batches of
128, and mean squared error (MSE). Training and validation loss use wholly
normal windows. Training runs for up to 30 epochs, stops after five epochs
without improved validation loss, and restores the best weights.

For each feature, the score starts with the mean squared reconstruction error
across its 60 window positions in the normalized input space. The normalized AE
score adds the two feature errors after standardizing each one with its mean
and population standard deviation from **all complete training windows**,
including those containing anomalies. The raw-sum AE score adds the two errors
directly. Its scale is twice that of the previous joint MSE, up to rounding.

Both score thresholds are fitted at the 99th percentile on the same validation
windows, where all 60 events are normal, including the endpoint. The checkpoint
saves the weights, feature order, input normalization and error statistics,
both thresholds, window counts, and configuration.

To recalibrate an existing checkpoint with its saved weights and normalization
statistics, choose a new output file and evaluate that copy.

```sh
python -m models.train recalibrate --checkpoint autoencoder.pt --output autoencoder-calibrated.pt
python -m models.train evaluate --checkpoint autoencoder-calibrated.pt
```

Recalibration fits the error statistics and thresholds using the saved model
weights and input normalization. Older checkpoints need this step before
evaluation.

The comparison reruns the rolling z-score baseline on the test split with a
60-row history and a threshold of 3.0. Both methods are evaluated from the
61st test event onward. The primary comparison labels each endpoint by its
own anomaly status. Per-type rows compare one anomaly type against all normal
endpoints. Precision, recall, and F1 use the fixed thresholds, while ROC-AUC
ranks the scores directly. Groups with no scored positives are marked N/A.
Milestone 1 baseline metrics used the full series.

The `contains anomaly in history` diagnostic uses the same normalized AE alerts
with a positive label if any of the 60 events is anomalous, including the
endpoint. The endpoint report also counts false positives with and without an
earlier anomaly in their windows. When the normalized AE raises zero alerts,
the report shows score percentiles for normal and anomalous endpoints for both
methods.

The raw-sum and normalized AE rows use the same endpoint labels and test events.
Each feature's share is its sum of absolute score contributions divided by the
sum for both features on these events. Absolute values keep signed standardized
contributions from canceling. The raw feature MSEs are nonnegative.

### Default checkpoint results

Recalibration used the existing weights. Across 5,989 complete training
windows, the error means for `feature_a` and `feature_b` were 0.26862034 and
0.29388855, with population standard deviations of 0.39606797 and 0.39448880.
Both thresholds used the 821 entirely normal validation windows out of 1,957
complete validation windows.

| Score | Validation windows | 99th-percentile threshold |
| --- | ---: | ---: |
| Raw-sum AE | 821 | 0.167017 |
| Normalized AE | 821 | -1.000580 |

Both methods scored the same 1,956 test events, including 1,927 normal events,
16 spikes, and 13 correlation breaks. The full 2,016-event chronological test
split contained zero level-shift events. All level shifts fell in earlier
splits, with 30 in training and 37 in validation. Measuring level-shift
performance requires another held-out test set with level shifts.

| Group | Normalized AE precision | Normalized AE recall | Normalized AE F1 | Normalized AE ROC-AUC | Z-score precision | Z-score recall | Z-score F1 | Z-score ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 0.0250 | 0.8621 | 0.0486 | 0.7073 | 0.8462 | 0.7586 | 0.8000 | 0.9747 |
| spike | 0.0161 | 1.0000 | 0.0318 | 0.7797 | 0.8000 | 1.0000 | 0.8889 | 1.0000 |
| level_shift | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| correlation_break | 0.0091 | 0.6923 | 0.0181 | 0.6181 | 0.6000 | 0.4615 | 0.5217 | 0.9435 |

The normalized AE raised 1,000 alerts. With endpoint labels, 25 were true
positives and 975 were false positives. Of the false positives, 80 had a fully
normal window and 895 had an earlier anomaly in the window.

| Label | Positive windows | Normalized AE alerts | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| contains anomaly in history | 1,036 | 1,000 | 0.9200 | 0.8880 |

| Group | Raw-sum AE precision | Raw-sum AE recall | Raw-sum AE F1 | Raw-sum AE ROC-AUC | Normalized AE precision | Normalized AE recall | Normalized AE F1 | Normalized AE ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 0.0250 | 0.8621 | 0.0486 | 0.7073 | 0.0250 | 0.8621 | 0.0486 | 0.7073 |
| spike | 0.0161 | 1.0000 | 0.0318 | 0.7797 | 0.0161 | 1.0000 | 0.0318 | 0.7797 |
| level_shift | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| correlation_break | 0.0091 | 0.6923 | 0.0181 | 0.6182 | 0.0091 | 0.6923 | 0.0181 | 0.6181 |

Correlation-break ROC-AUC fell by 0.00012 from the previous joint MSE's 0.6182.
The absolute change was below the prespecified 0.02 threshold for a meaningful
difference.

| Score | `feature_a` share | `feature_b` share |
| --- | ---: | ---: |
| Raw-sum AE | 47.47% | 52.53% |
| Normalized AE | 49.40% | 50.60% |

## Milestone 3 Redis Streams

Use Redis 7 or newer and the frozen run-15 checkpoint from Milestone 2.
Install the project with `python -m pip install ".[dev]"`. On Windows,
Redis documents installation through WSL or Memurai.
[Redis installation on Windows](https://redis.io/docs/latest/operate/oss_and_stack/install/install-redis/install-redis-on-windows/)

For the local benchmark, save this configuration as `blip-redis.conf` and run
`redis-server blip-redis.conf`.

```conf
bind 127.0.0.1
port 6389
save ""
appendonly no
```

Run the consumer and then the producer in separate terminals. Point
`--checkpoint` to the existing `run-15.pt`. Use a new run ID and labels file
for each producer invocation.

```sh
python -m streaming.consumer --redis-url redis://127.0.0.1:6389/0 --checkpoint run-15.pt --sha256 6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266
python -m streaming.producer --redis-url redis://127.0.0.1:6389/0 --run-id demo-01 --labels demo-01.labels.jsonl --rate 1000
```

`blip:events` carries the run ID, zero-based sequence, simulator timestamp,
features, and write time. Labels go to JSON Lines on disk. The output stream
`blip:scores` records the run ID, sequence, timestamp, score, alert flag,
and input and output write times. The first six events populate rolling state,
so sequence 6 is the first score. The default cutoff is the checkpoint's p99.
`--precision-70` on the consumer selects the documented cutoff using the
original validation sweep. Streamed data never fits normalization or cutoffs.

Use one active consumer per Redis database. Restart it with the same checkpoint
and cutoff to resume a run. It drains pending deliveries before accepting new
ones. Redis commits an output, rolling state, and acknowledgement in one script,
in that order. Warm-up entries commit state and acknowledgement. The consumer
verifies the expected checkpoint SHA-256 before loading and again at exit.
[Redis consumer groups](https://redis.io/docs/latest/commands/xreadgroup/)

### Reproduce the load measurements

Run the benchmark on a separate database with the same Redis configuration.
It runs concurrent publication and scoring at three rates. Each load sends
the complete default seed-42 simulator series as one stream run. The comparison
builds batch spans over those same events in that order using the same scorer.
It fails on the first out-of-tolerance score, alert disagreement, or missing or
duplicate output sequence.

```sh
python -m streaming.benchmark --redis-url redis://127.0.0.1:6389/10 --checkpoint run-15.pt --sha256 6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266 --labels-dir benchmark-labels
```

The server clock timestamps both input and output writes. Detection latency
includes waiting in the stream. Scoring throughput is the number of intervals
between scores divided by the elapsed time from the first score to the last.
The absolute score tolerance is `2e-5`, with zero relative tolerance. Alert
flags must match exactly.

For integration tests, point `BLIP_TEST_REDIS_URL` at a test database free of
Blip streams and run `python -m pytest`. The crash tests leave Redis running
and restart the consumer before commit and after a commit whose reply is lost.

### Measured load results

One producer thread and one consumer ran on an Intel Core i3-1115G4
(2 cores, 4 logical processors, 8 GB RAM) with Windows 11 Pro, Python 3.11.18,
PyTorch 2.11.0+cpu, redis-py 8.2.0, and Redis 8.12.0 on loopback. The Redis
server used the MSYS2 Windows build with persistence disabled for the benchmark.
[Redis 8.12.0 for Windows](https://github.com/redis-windows/redis-windows/releases/tag/8.12.0)

| Target producer rate | Achieved producer events/sec | Achieved consumer scores/sec | Latency p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unthrottled | 2,803.9 | 1,450.1 | 2,514.354 | 3,264.190 | 3,343.617 |
| 1,000 events/sec | 1,005.2 | 1,005.0 | 1.564 | 6.169 | 59.031 |
| 100 events/sec | 100.0 | 100.0 | 1.269 | 1.465 | 1.690 |

Each run produced 10,074 scores with gap-free sequences from 6 through 10,079.
The maximum absolute batch difference was `1.52587891e-5` in each run and all
30,222 alert decisions matched. Run 15's SHA-256 matched the expected value
before and after each load level.

At unthrottled load, normalization and single-event inference took 320.0 us
per score and the Redis commit took 293.8 us. The serial scoring and commit
path limited throughput and the faster producer built a queue. At 100 events/sec
the consumer kept pace with the producer and p95 latency was 1.465 ms.

## Milestone 4 drift detection and retraining

### Validation selection rule

Before tuning, the false-alarm target was set to zero on a validation stretch
with no injected shift. The first 480 validation events supply the frozen
score reference, and the remaining 1,536 events supply the drift-free tuning
stretch. The input references are the two raw feature columns from the
training split. Each two-sided KS comparison uses the `alpha / 2` cutoff.
This is the Bonferroni cutoff for the two input features and the same corrected
cutoff is used for score drift. An alarm is emitted on the Kth consecutive
flagged evaluation and can rearm after a clean evaluation.

The candidate grid is the Cartesian product of W in {240, 720, 1,440}, alpha
in {0.01, 0.001}, and K in {3, 6}. Among candidates with zero alarms, choose
the shortest W, then largest alpha, then smallest K. If none qualifies, stop
and report the lowest false-alarm count. The 240-event window spans four
hours at the simulator's one-minute cadence. The 1,440-event candidate spans
the full daily cycle.

| W | Alpha | K | Validation false alarms |
| ---: | ---: | ---: | ---: |
| 240 | 0.01 | 3 | 1 |
| 240 | 0.01 | 6 | 1 |
| 240 | 0.001 | 3 | 1 |
| 240 | 0.001 | 6 | 1 |
| 720 | 0.01 | 3 | 2 |
| 720 | 0.01 | 6 | 2 |
| 720 | 0.001 | 3 | 2 |
| 720 | 0.001 | 6 | 2 |
| 1440 | 0.01 | 3 | 0 |
| 1440 | 0.01 | 6 | 0 |
| 1440 | 0.001 | 3 | 0 |
| 1440 | 0.001 | 6 | 0 |

The locked profile is **W = 1,440, alpha = 0.01, K = 3**. This is the
shortest qualifying window, with zero validation alarms.

The held-out experiment adds +2.0 raw units to `feature_a` from zero-based
index 1,500 of the chronological test split onward. The settings are locked on
validation before scoring that experiment. A separate adaptation stream uses
seed 2026 and an onset of 4,000 for the same level shift. The adaptation gate
uses only its own recent holdout.

### Held-out drift results

The input references contain 6,048 training events and the score reference
contains 474 validation scores. The detector evaluates at every eligible event.
Input checks start after W events, and the score check waits until every event
in that same window has a score. Detector inputs are features and scores.

| Seed | First post-onset alarm | Delay (events) | Pre-onset alarms | No-shift false alarms |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 1,572 | 72 | 0 | 0 |
| 43 | 1,566 | 66 | 0 | 0 |
| 44 | 1,542 | 42 | 0 | 0 |

Median detection delay was **66 events**, or **66 minutes** at one event per
minute. The no-shift controls retain the simulator's seasonal cycle and point
anomalies. Successive KS windows overlap, so the false-alarm result describes
these runs and the selected settings. [SciPy two-sample KS test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)

### Retraining gate

The independent seed-2026 adaptation run alarmed at index 4,036. The trigger
used the 2,880 most recent normal events available through that index. It fit
on the earlier 2,304 and held out the latest 576. Anomaly rows act as gaps, so
neither fitting nor validation treats events separated by anomalies as adjacent.
Both models used run 15's saved normalization to compare MSE on the same 526
fully normal holdout spans. The candidate also derived its p99 threshold on
those spans. The candidate must have strictly lower finite MSE to become active.

| Checkpoint | Recent holdout MSE | SHA-256 |
| --- | ---: | --- |
| Frozen run 15 · active | 0.195836850 | `6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266` |
| Candidate · rejected | 0.211459770 | `02522fe709144e0ab0ba6296d7225ee16923695c4531c285b92b948a950a046f` |

The gate kept run 15 active. The first eligible alarm arrived 36 events after
the adaptation shift. All 37 shifted events available by then fell inside
the recent holdout, leaving candidate fitting on pre-shift data. Redis replay
reproduced the same alarm, losses, candidate hash, and rejection. The frozen
checkpoint and its Milestone 2 anomaly evaluation were preserved.

### Reproduce the experiment and run the Redis trigger

From the project root, with `run-15.pt` pointing to the frozen checkpoint:

```sh
python -m drift.experiment tune --checkpoint run-15.pt --sha256 6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266 --profile drift-profile.npz
python -m drift.experiment test --checkpoint run-15.pt --sha256 6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266 --profile drift-profile.npz
python -m drift.experiment adapt --checkpoint run-15.pt --sha256 6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266 --profile drift-profile.npz --candidate candidate.pt
```

Pass `--drift-profile drift-profile.npz` to the Redis consumer for a fresh
run ID. The consumer uses the same detector as offline replay and writes
alarms to `blip:drift` with the source sequence and KS evidence. Redis commits
the alarm and detector history with the score and acknowledgement, so a consumer
restart resumes the previous window and streak.

Start the following worker against an explicitly designated adaptation run.
Publish that run's labeled source frame using `streaming.producer.produce`
and pass its separate label file to the worker. The worker reads through the
first alarm with sufficient normal history. It emits the gate result, both
hashes, and the active checkpoint path. Use that path when starting a new
scoring run.

```sh
python -m drift.worker --redis-url redis://127.0.0.1:6389/0 --run-id adaptation-01 --labels adaptation-01.labels.jsonl --checkpoint run-15.pt --sha256 6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266 --candidate candidate.pt
```

## Milestone 5 FastAPI service

Install the project with `python -m pip install ".[dev]"`. Start Redis and
the existing scoring consumer as described above. Start the consumer with
`--drift-profile drift-profile.npz` to publish drift state for new runs.
From the project root, point the API at the existing frozen checkpoint and
locked profile:

```sh
python -m api --checkpoint run-15.pt --drift-profile drift-profile.npz --redis-url redis://127.0.0.1:6389/0
```

The API binds to **127.0.0.1:8000** and has no authentication. One API process
manages one producer. Use a dedicated Redis database for that producer so its
event counter measures only the managed run. The service verifies the run-15
SHA-256 at startup. If Redis is unavailable, `/health` reports `degraded` and
saved reports remain available.

The score and alert routes return the newest available records in stream append
order, oldest first within the response. Simulator sequence numbers restart
at zero for each run. Limits default to 100 and accept 1 through 1,000. Drift
status reports the most recent alarm timestamp and last-flag timestamp
separately, with the consecutive count from the latest scored run's rolling
state. Unknown counts or timestamps are `null`.

In an isolated Redis replay with the frozen run-15 model and locked drift
profile, `/drift/status` reported both `alarm_time` and `last_flagged_time` at
`2025-01-07T00:00:00Z` on the third consecutive flag. By the sixth flag,
`last_flagged_time` had advanced to `2025-01-07T00:03:00Z`. `alarm_time`
still showed the original time, and Redis held one alarm.

The bundled JSON snapshots contain the recorded Milestone 2 and Milestone 3
results. Use `--evaluation-file` and `--benchmark-file` to point at alternate
saved JSON files. An absent report returns a 404 with `saved_results_missing`.
There is no model fitting or evaluation in any request. The producer controls
launch the existing simulator producer and stop only the process this API
started. The default rate is 100 events/sec and `--rate` changes that rate.
Each run writes its label file under `--labels-dir`, which defaults to
`blip-labels`.

The stream control responses sample the scoring group's `XINFO GROUPS` counts
and the consumer heartbeat together in Redis at request time. `consumer_lag`
is the sum of undelivered and pending messages when both counts and a live
heartbeat are available. Otherwise it is `null`. The scoring consumer CLI
refreshes `blip:scoring:heartbeat` about once a second with a five-second TTL.
Ctrl+C removes the consumer's own heartbeat on exit. If the consumer is killed
or cannot reach Redis, the marker expires five seconds after its last refresh.
`state` reports the managed producer. A stopped producer can still have live
lag while the scoring consumer runs and drains the queue.

### Dashboard guidance

Show the saved overall endpoint F1 values together, with their operating points
labeled.

| Method | Endpoint F1 |
| --- | ---: |
| Lagged AE (p99) | 0.5208 |
| Lagged AE (precision-70) | 0.6000 |
| Rolling z-score | 0.8000 |

Label the saved throughput and latency figures as a laptop benchmark with
Redis on loopback. Display `null` consumer lag as unavailable.

### Endpoint examples

```sh
curl -sS http://127.0.0.1:8000/health
curl -sS 'http://127.0.0.1:8000/scores/recent?limit=5'
curl -sS 'http://127.0.0.1:8000/alerts/recent?limit=5'
curl -sS http://127.0.0.1:8000/drift/status
curl -sS http://127.0.0.1:8000/evaluation/results
curl -sS http://127.0.0.1:8000/benchmarks
curl -sS -X POST http://127.0.0.1:8000/stream/start
curl -sS http://127.0.0.1:8000/stream/status
curl -sS -X POST http://127.0.0.1:8000/stream/stop
```

A second start during an active run returns HTTP 409 with
`{"code":"producer_running","message":"The simulator producer is already running."}`.
All endpoint errors use `code` and `message` fields. Redis integration tests
use the same `BLIP_TEST_REDIS_URL` setup as Milestone 3.

## Milestone 6 React dashboard

Start Redis and the scoring consumer as described in Milestones 3 and 4.
Use the locked drift profile on the consumer to publish live drift status.
Start the API from the repository root:

```sh
python -m api --checkpoint run-15.pt --drift-profile drift-profile.npz --redis-url redis://127.0.0.1:6389/0
```

In a second terminal, install and start the dashboard:

```sh
cd dashboard
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/` for the desktop dashboard. The dashboard and API
bind to localhost and have no authentication. Vite forwards the dashboard's
allowlisted requests to `http://127.0.0.1:8000` without browser CORS changes.
To override that single upstream URL, set `BLIP_API_BASE_URL` in
`dashboard/.env.local` and restart Vite.

```dotenv
BLIP_API_BASE_URL=http://127.0.0.1:8000
```

The score chart and producer status refresh every two seconds. Drift and saved
reports refresh every five seconds. The producer buttons start and stop the
existing simulator stream. If the API becomes unreachable, all five panels
replace their data with an outage message. The dashboard displays the saved
thresholds, model metrics, and drift state from API responses.

From `dashboard/`, run `npm test` for the view and route tests and `npm run build`
for the production bundle. `npm run preview` serves that bundle with the same
allowlist and API proxy on loopback.

## Milestone 7 Docker Compose

The stack was measured on Windows with Docker Desktop 4.101.0 and WSL 2.

**Milestone 7 complete.** The Compose stack, packaging verifier, and both
container test suites passed.

Install Docker with the Compose plugin and use Linux containers. From the
repository root, run:

```sh
docker compose up --build -d --wait
```

- Dashboard: [http://127.0.0.1:5173/](http://127.0.0.1:5173/)
- API: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

The dashboard shows the saved evaluation and benchmark reports as soon as it
loads. Click **Start** in **Simulator producer** for live scores. The API starts
the same producer it uses outside Docker. Click **Stop** to end that run.
The consumer runs independently and maintains its own Redis heartbeat.

The dashboard and API ports publish on `127.0.0.1` only. There is no
authentication. Redis and the consumer have no host port. If the local
development stack already uses port 5173 or 8000, set `BLIP_DASHBOARD_PORT` or
`BLIP_API_PORT` in a repository-root `.env` for the host port. The dashboard
proxies its existing routes to `BLIP_API_BASE_URL`, which defaults to
`http://api:8000` on the Compose network. If you change that origin, rebuild
the dashboard with `docker compose up --build`.

### Services and base images

| Service | Image or base image | Readiness check |
| --- | --- | --- |
| Redis | `redis:8.12.0-alpine` matches the benchmark version on Linux. Snapshotting and AOF are disabled. | `redis-cli ping` |
| API | `python:3.11.15-slim-bookworm` matches the project's Python version and supports the CPU PyTorch wheel. | `/health` must report the verified checkpoint and reachable Redis |
| Consumer | Reuses the API's Python image and the same frozen checkpoint. | The Redis heartbeat must exist with a positive TTL |
| Dashboard | `node:24.16.0-bookworm-slim` builds the locked Vite app. `nginxinc/nginx-unprivileged:1.31.2-alpine` serves the static files as a non-root user. | HTTP GET of the static home page |

The Python Dockerfile copies the frozen run-15 checkpoint, the locked drift
profile, and the two saved reports. It calls the existing checkpoint verifier
during the build and at API startup. The profile contains training feature
references and validation score references. The build context allowlist
excludes held-out event files, virtual environments, local Redis dumps, Node
modules, and caches. The simulator generates its events at runtime.

The clean application-image build took **3 min 37.58 s**. This is the wall
time from the first start to the last completion in the original zero-cache
BuildKit records. The Python image build took 217.58 s and the dashboard build
took 40.50 s. The builds ran in parallel. This timing covers the image build
phase. Container startup is measured separately.

Final sizes reported by `docker images` on the Windows host:

| Image | Size |
| --- | ---: |
| `blip-python:milestone-7` (API and consumer) | 1.82 GB |
| `blip-dashboard:milestone-7` | 82.7 MB |
| `redis:8.12.0-alpine` | 174 MB |

Use a fresh Docker host or an isolated builder to measure a new first start:

```sh
time docker compose up --build -d --wait
docker compose images
```

Stop the stack with `docker compose down`. Start it again with
`docker compose up -d --wait` to reuse the images and wait for healthchecks.
The Redis stream starts empty after `down` because persistence is disabled.

### Measured startup

Each timed run started with `docker compose down` and ran
`docker compose up -d --wait` using the existing images. The cold samples
were the first stack start after starting or restarting Docker Desktop. The
warm samples recreated the containers with Docker Desktop already running.
Compose wall time includes container startup and waiting for health. Service
times are from container start to the first healthy event.

| Baseline run | Compose wall time (s) | Redis (s) | API (s) | Consumer (s) | Dashboard (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 25.20 | 5.32 | 6.74 | 12.94 | 5.39 |
| Warm 1 | 20.42 | 5.24 | 7.75 | 7.11 | 5.21 |
| Warm 2 | 18.31 | 5.20 | 5.91 | 5.82 | 5.20 |
| Warm 3 | 18.41 | 5.21 | 5.80 | 5.83 | 5.21 |

The baseline Redis and dashboard probes reached healthy in 5.20–5.39 s.
Both keep their 10 s start periods. For the API and consumer, add one 5 s
startup probe interval and the 3 s probe timeout to the slowest baseline
start, then round up to the next 5 s. The start periods are 20 s for the API
and 25 s for the consumer, down from 45 s each.

| Final run | Compose wall time (s) | Redis (10 s budget) | API (20 s budget) | Consumer (25 s budget) | Dashboard (10 s budget) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 28.58 | 8.36 | 6.58 | 11.93 | 5.25 |
| Warm 1 | 21.61 | 5.54 | 5.90 | 5.85 | 5.24 |
| Warm 2 | 18.02 | 5.20 | 5.78 | 5.75 | 5.20 |
| Warm 3 | 18.33 | 5.19 | 5.75 | 5.70 | 5.17 |

All four services were healthy within their start periods in every final
run. Each warm run completed `down` and recovered without rebuilding.
Docker reported four distinct container IDs per service and the same image
ID per service across the four final runs.

### Windows port conflicts

Stop any local Blip API or dashboard process before starting Compose on the
default ports. On this host, a local API (PID 15852) held port 8000 and a
local dashboard (PID 14416) held port 5173. Compose started after both local
processes were stopped.

Find the current listeners and read their PIDs from the last column:

```powershell
netstat -ano | findstr /I LISTENING | findstr /C:":8000 " /C:":5173 "
```

Replace `YOUR_PID` with a PID from that output. Check the process name
before stopping the local Blip process. Repeat for the other port if needed.

```powershell
tasklist /FI "PID eq YOUR_PID"
taskkill /PID YOUR_PID /F
```

### Container verification

`docker/verify.sh` passed on a fresh stack. Redis, API, consumer, and
dashboard reached healthy in 5.31 s, 6.02 s, 5.94 s, and 5.43 s respectively.
The in-container checkpoint SHA-256 matched
`6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266`.
The runtime audits passed for application data and static files, non-root
runtime users, and the build and test executable checks. Compose inspection
and Windows TCP listeners both showed only `127.0.0.1:8000` and
`127.0.0.1:5173` published from the stack.

Chrome rendered the saved evaluation for 1,956 events and all three
benchmark rows. Start returned HTTP 200 and live scores appeared. The
running API sample showed 385 events and a consumer lag of one event. Stop
returned HTTP 200 and left the producer stopped with 394 events and zero lag.

The Linux container passed all 45 Python tests and Ruff. The dashboard
container passed all 8 tests. The platform-aware drift restart test also
passed with native Windows Python.

The original Linux suite had 44 passes and 1 failure. An isolated rerun
reproduced the mismatch in the drift restart test.
For the synthetic fixture, streaming emitted the drift alarm at event 78
and offline replay at event 79. In the API image, the same scorer evaluated
in batch and one span at a time differed on 35 of 114 scores, with a
maximum absolute difference of `1.1920928955078125e-07`. Replay without Redis
reproduced both alarm sequences. At event 76, the score KS p-value was
0.014787282 for batch scoring and 0.004653401 for single-span scoring. Only
the Linux single-span p-value crossed the 0.005 cutoff at that event.

### Windows and Linux numerical verification

The table records the score KS p-value and consecutive flag count for the
unchanged scorer on the synthetic fixture. This fixture raises an alarm
after three flags. The event-78 and event-79 p-values agree to the precision
shown. The Linux single-span streak started one event earlier, at 76.

| Platform and inference path | Event 78 score p | Flags at 78 | Event 79 score p | Flags at 79 | Alarm event |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows batch | 0.000832831 | 2 | 0.000146964 | 3 | 79 |
| Windows single span | 0.000832831 | 2 | 0.000146964 | 3 | 79 |
| Linux batch | 0.000832831 | 2 | 0.000146964 | 3 | 79 |
| Linux single span | 0.000832831 | 3 | 0.000146964 | 4 | 78 |

Across platforms, the maximum absolute difference on this fixture for scores
at or below 1 was `1.19e-7` in batch and `5.96e-8` in single-span inference.
The maximum across all 114 scores was `3.81e-6` for both paths. The Windows
streaming benchmark recorded exact alert agreement and a maximum nonzero
score difference of `1.52587891e-5`. Its absolute tolerance remains `2e-5`.
The drift test still requires exact alarm-event agreement. A score difference
of about `1e-7` can change the rank of a nearly tied score and yield a much
larger p-value change. The fixture's 0.005 p-value cutoff was preserved.

An isolated candidate used fixed-size float32 inference batches, one CPU
thread, and deterministic PyTorch algorithms. It reproduced exact batch
and single-span scores within each platform on all 114 fixture spans, with
an alarm at event 79 for both paths. The frozen endpoint results reproduced
to their reported precision on both platforms. The three locked drift alarm
indices and delays reproduced as 1,572 (72), 1,566 (66), and 1,542 (42), with
zero pre-onset alarms and zero false alarms in the no-shift controls.

| Locked retraining check | Expected | Windows candidate | Linux candidate |
| --- | ---: | ---: | ---: |
| First eligible alarm | 4,036 | 4,036 | 4,036 |
| Active holdout MSE | 0.195836850 | 0.195836850 | 0.195836850 |
| Retrained holdout MSE | 0.211459770 | 0.211459770 | 0.211459771 |

Both gates rejected the retrained model. The Linux retrained holdout MSE
moved at the locked nine-decimal precision, so the candidate scorer was
discarded. The scorer, frozen checkpoint, and test split are unchanged.
The restart test compares the complete alarm sequence exactly with a local
replay of the streamed scores. It also pins the measured alarm event on
each platform and allows at most one event of difference between the
Windows and Linux fixture results.

### Reproduce container verification

Confirm the pinned Python and Node base images pull successfully:

```sh
docker pull python:3.11.15-slim-bookworm
docker pull node:24.16.0-bookworm-slim
```

On the first verified start, open the dashboard and check both saved reports.
Use **Start** and **Stop** to verify the live scores, lag, drift polling, and
producer state. Then stop the stack and use the packaging verifier to bring
it back up from the built images:

```sh
docker compose ps
docker compose down
sh docker/verify.sh
```

The verifier checks each service's first healthy event against its startup
period, the loopback port bindings, the API container's checkpoint hash, and
the final images for unexpected application files and build tools. Open the
dashboard again after the verifier passes to confirm the restarted stack
serves the saved reports.

Run the existing suites in their build-stage test images, with Redis tests
using database 15 and the demo using database 0:

```sh
docker compose run --build --rm python-tests
docker compose run --build --rm dashboard-tests
```

### Verification failure log

| Failure | Cause | Resolution |
| --- | --- | --- |
| Bind errors on ports 8000 and 5173 | The local API and dashboard already held those ports. | Stopped the local processes before starting Compose. |
| Docker engine pipe missing | Docker Desktop was stopped at the start of verification. | Started Docker Desktop and checked the Linux engine connection. |
| API timing reported as 199.92 s | The retrospective audit used the healthy event it found in an already-running stack. Its input lacked a paired startup event. | Measured fresh containers and required a matching start event before the first healthy event. |
| Fresh verifier reported missing API startup events | The first event query had an incomplete timeline. A later read returned both events for that container. | The verifier starts a live event subscription before Compose and waits for the healthy transitions to arrive. |
| Linux Python drift replay expected alarm 79 and observed alarm 78 | Batch and single-span scorer outputs differed at float32 precision, which changed the score KS decision at event 76. | Added exact local replay and platform-specific alarm assertions. The Linux suite passed all 45 tests. |
| Deterministic candidate failed the locked Linux holdout MSE | The retrained MSE reproduced as 0.211459771 at nine decimals. | Kept the original scorer and recorded the platform comparison. |
| Ruff reported `EXE002` in the Windows-built test image | The Windows build context marked copied Python files executable. | Removed executable bits from the copied Python files in the test stage. Ruff passed. |
