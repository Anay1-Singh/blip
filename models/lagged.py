"""Train, validate, and evaluate a lagged current-event predictor on CPU."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import DataLoader

from baselines.metrics import classification_metrics, roc_auc
from baselines.rolling_zscore import rolling_zscore
from models.autoencoder import LaggedAutoencoder
from models.train import (
    ANOMALY_TYPES,
    BASELINE_THRESHOLD,
    BASELINE_WINDOW,
    DEVICE,
    FEATURES,
    Normalizer,
    TrainConfig,
    _comparison_cells,
    _print_comparison,
    _split_windows,
    calibrate_threshold,
)
from models.windows import Windows, split_events
from simulator.generate import generate_events

PRECISION_TARGET = 0.70


@dataclass(frozen=True)
class LaggedConfig:
    """Predictor settings and the independently fixed dataset settings."""

    lag: int = 5
    hidden: int = 32
    latent: int = 4
    epochs: int = TrainConfig.max_epochs
    learning_rate: float = TrainConfig.learning_rate
    training_seed: int = TrainConfig.seed
    data_seed: int = TrainConfig.seed
    length: int = TrainConfig.length
    anomaly_rate: float = TrainConfig.anomaly_rate
    batch_size: int = TrainConfig.batch_size
    patience: int = TrainConfig.patience

    def __post_init__(self) -> None:
        if not 1 <= self.lag <= BASELINE_WINDOW:
            raise ValueError(
                f"lag must be from 1 to {BASELINE_WINDOW} for shared support"
            )
        if (
            min(self.hidden, self.latent, self.epochs, self.batch_size, self.patience)
            < 1
        ):
            raise ValueError(
                "layer sizes, epochs, batch size, and patience must be positive"
            )
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")


def build_spans(events: pd.DataFrame, normalizer: Normalizer, lag: int) -> Windows:
    """Build past-plus-target spans within a chronological split."""
    return _split_windows(events, FEATURES, normalizer, lag + 1)


def _predict_target(model: LaggedAutoencoder, spans: Tensor) -> tuple[Tensor, Tensor]:
    context = spans[:, : -model.feature_count]
    target = spans[:, -model.feature_count :]
    return model.predict(context), target


@torch.inference_mode()
def score_spans(model: LaggedAutoencoder, spans: Tensor) -> Tensor:
    """Score normalized spans with the frozen predictor's endpoint error."""
    model.eval()
    prediction, target = _predict_target(model, spans)
    return (prediction - target).square().sum(dim=1)


@torch.inference_mode()
def endpoint_errors(
    model: LaggedAutoencoder, spans: NDArray[np.float32], batch_size: int
) -> NDArray[np.float32]:
    """Sum the squared errors of the current event's normalized features."""
    scores = [
        score_spans(model, batch).numpy()
        for batch in DataLoader(torch.from_numpy(spans), batch_size=batch_size)
    ]
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def _fit_model(
    model: LaggedAutoencoder,
    training: Windows,
    validation: Windows,
    config: LaggedConfig,
) -> tuple[int, float]:
    train_spans = training.values[training.entirely_normal]
    validation_spans = validation.values[validation.entirely_normal]
    if not len(train_spans) or not len(validation_spans):
        raise ValueError("training and validation each need an entirely normal span")

    train_batches = DataLoader(
        torch.from_numpy(train_spans), batch_size=config.batch_size, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.MSELoss()
    best_epoch = 0
    best_loss = float("inf")
    best_weights = deepcopy(model.state_dict())
    for epoch in range(1, config.epochs + 1):
        model.train()
        for batch in train_batches:
            optimizer.zero_grad()
            prediction, target = _predict_target(model, batch)
            loss_function(prediction, target).backward()
            optimizer.step()
        validation_scores = endpoint_errors(model, validation_spans, config.batch_size)
        validation_loss = float(validation_scores.mean()) / model.feature_count
        print(f"Epoch {epoch:02d}  validation endpoint MSE {validation_loss:.6f}")
        if validation_loss < best_loss:
            best_epoch = epoch
            best_loss = validation_loss
            best_weights = deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_weights)
    return best_epoch, best_loss


def train(config: LaggedConfig, checkpoint_path: Path) -> None:
    """Fit the predictor on training and calibrate its threshold on validation."""
    torch.set_num_threads(1)
    torch.manual_seed(config.training_seed)
    events = generate_events(config.length, config.anomaly_rate, config.data_seed)
    training_events, validation_events, _ = split_events(events)
    normalizer = Normalizer.fit(training_events[list(FEATURES)])
    training = build_spans(training_events, normalizer, config.lag)
    validation = build_spans(validation_events, normalizer, config.lag)
    model = LaggedAutoencoder(config.lag, config.hidden, config.latent).to(DEVICE)
    best_epoch, best_loss = _fit_model(model, training, validation, config)
    threshold = calibrate_threshold(
        endpoint_errors(model, validation.values, config.batch_size), validation
    )
    calibration_count = int(validation.entirely_normal.sum())
    torch.save(
        {
            "model_state": model.state_dict(),
            "normalizer": asdict(normalizer),
            "config": asdict(config),
            "threshold": threshold,
            "calibration_count": calibration_count,
            "best_epoch": best_epoch,
            "best_validation_mse": best_loss,
        },
        checkpoint_path,
    )
    print(f"Best validation MSE {best_loss:.6f} at epoch {best_epoch}.")
    for name, split, spans in (
        ("Training", training_events, training),
        ("Validation", validation_events, validation),
    ):
        print(
            f"{name} fitting support: {len(split)} events, {config.lag} lagged warm-up, "
            f"{len(spans.values)} complete spans, {spans.entirely_normal.sum()} fully normal."
        )
    print(
        f"Validation calibration: {calibration_count} fully normal spans, p99 {threshold:.9f}."
    )
    print(f"Saved {checkpoint_path}.")


def _load_model(
    checkpoint_path: Path | BinaryIO,
) -> tuple[dict, LaggedConfig, LaggedAutoencoder]:
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    config = LaggedConfig(**checkpoint["config"])
    model = LaggedAutoencoder(config.lag, config.hidden, config.latent).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint, config, model


def validation_precision_cutoff(checkpoint_path: Path | BinaryIO) -> float | None:
    """Report the validation PR sweep and return its precision-70 cutoff, if any."""
    checkpoint, config, model = _load_model(checkpoint_path)
    events = generate_events(config.length, config.anomaly_rate, config.data_seed)
    _, validation, _ = split_events(events)
    spans = build_spans(validation, Normalizer(**checkpoint["normalizer"]), config.lag)
    labels = ~spans.normal_end
    positives = int(labels.sum())
    print(
        f"Validation endpoints: {positives} positive, {len(labels) - positives} negative."
    )
    if positives < 5:
        print("At least five positive validation endpoints are needed for selection.")
        if not positives:
            print("Validation recall is N/A because there are no positive endpoints.")
        return None

    scores = endpoint_errors(model, spans.values, config.batch_size).astype(np.float64)
    order = scores.argsort()
    thresholds = np.union1d(scores, [checkpoint["threshold"]])
    starts = np.searchsorted(scores[order], thresholds, side="left")
    alerts = len(scores) - starts
    true_positives = positives - np.r_[0, labels[order].cumsum()][starts]
    precision = np.divide(
        true_positives, alerts, out=np.zeros(len(alerts)), where=alerts > 0
    )
    recall = true_positives / positives
    eligible = np.flatnonzero(precision >= PRECISION_TARGET)
    chosen = max(
        eligible, key=lambda i: (recall[i], precision[i], thresholds[i]), default=None
    )
    best = max(
        range(len(thresholds)), key=lambda i: (precision[i], recall[i], thresholds[i])
    )

    saved = np.searchsorted(thresholds, checkpoint["threshold"])
    example_indices = set(np.linspace(0, len(thresholds) - 1, 5, dtype=int)) | {saved}
    example_indices.add(best if chosen is None else chosen)
    print(f"Validation sweep: {len(thresholds)} thresholds, {len(eligible)} qualify.")
    print("| Threshold | Alerts | Precision | Recall | Note |")
    print("| ---: | ---: | ---: | ---: | --- |")
    for i in sorted(example_indices):
        notes = []
        if i == saved:
            notes.append("Saved p99")
        if i == chosen:
            notes.append("Selected")
        if chosen is None and i == best:
            notes.append("Best precision")
        print(
            f"| {thresholds[i]:.9f} | {alerts[i]} | {precision[i]:.4f} "
            f"| {recall[i]:.4f} | {', '.join(notes)} |"
        )
    if chosen is None:
        print(
            f"No threshold reaches precision {PRECISION_TARGET:.2f}. Best precision "
            f"{precision[best]:.4f} at threshold {thresholds[best]:.9f}."
        )
        return None

    print(
        f"Selected validation threshold {thresholds[chosen]:.17g} with precision "
        f"{precision[chosen]:.4f} and recall {recall[chosen]:.4f}."
    )
    return float(thresholds[chosen])


def _report(
    checkpoint_path: Path,
    split_name: str,
    json_output: bool = False,
    *,
    alternate_threshold: float | None = None,
) -> None:
    checkpoint, config, model = _load_model(checkpoint_path)
    events = generate_events(config.length, config.anomaly_rate, config.data_seed)
    split = split_events(events)[{"Validation": 1, "Test": 2}[split_name]]
    spans = build_spans(split, Normalizer(**checkpoint["normalizer"]), config.lag)
    shared = spans.end_rows >= BASELINE_WINDOW
    indices = spans.end_rows[shared]
    if not len(indices):
        raise ValueError(f"{split_name} split must contain rows scored by both methods")

    ae_scores = endpoint_errors(model, spans.values[shared], config.batch_size)
    baseline_scores = rolling_zscore(split[list(FEATURES)], BASELINE_WINDOW).to_numpy()[
        indices
    ]
    threshold = (
        checkpoint["threshold"] if alternate_threshold is None else alternate_threshold
    )
    labels = ~spans.normal_end[shared]
    history_labels = ~spans.entirely_normal[shared]
    types = split["anomaly_type"].to_numpy()
    scored_types = types[indices]
    groups = {"Overall": np.ones(len(indices), dtype=bool)}
    groups.update({name: ~labels | (scored_types == name) for name in ANOMALY_TYPES})
    endpoint_counts = {
        name: int(np.count_nonzero(scored_types == name))
        for name in ("normal", *ANOMALY_TYPES)
    }
    if json_output:
        metrics = {}
        for method, scores, cutoff in (
            ("lagged_ae", ae_scores, threshold),
            ("z_score", baseline_scores, BASELINE_THRESHOLD),
        ):
            metrics[method] = {}
            for group, mask in groups.items():
                group_labels = labels[mask]
                metrics[method][group.lower()] = (
                    {
                        **classification_metrics(group_labels, scores[mask], cutoff),
                        "roc_auc": roc_auc(group_labels, scores[mask]),
                    }
                    if group_labels.any()
                    else dict.fromkeys(("precision", "recall", "f1", "roc_auc"))
                )
        print(
            json.dumps(
                {
                    "split": split_name.lower(),
                    "scored_events": len(indices),
                    "endpoint_counts": endpoint_counts,
                    "threshold": threshold,
                    "calibration_count": checkpoint["calibration_count"],
                    "best_epoch": checkpoint["best_epoch"],
                    "best_validation_mse": checkpoint["best_validation_mse"],
                    "metrics": metrics,
                }
            )
        )
        return

    print(
        f"{split_name} support: {len(split)} events, {config.lag} lagged warm-up, "
        f"{BASELINE_WINDOW} baseline warm-up, {len(indices)} shared scored events."
    )
    counts = ", ".join(f"{count} {name}" for name, count in endpoint_counts.items())
    print(f"{split_name} scored endpoint counts: {counts}.")
    print(
        f"{split_name} full split level_shift events: {np.count_nonzero(types == 'level_shift')}."
    )
    if alternate_threshold is None:
        print(
            f"Validation calibration: {checkpoint['calibration_count']} fully normal spans, "
            f"p99 {threshold:.9f}."
        )
    else:
        print(f"Validation-selected precision-70 threshold {threshold:.17g}.")
    print(f"{split_name} endpoint comparison:")
    _print_comparison(
        groups,
        labels,
        (
            ("Lagged AE", ae_scores, threshold),
            ("Z-score", baseline_scores, BASELINE_THRESHOLD),
        ),
    )

    alerts = ae_scores >= threshold
    false_positives = alerts & ~labels
    full_labels = split["is_anomaly"].to_numpy(dtype=bool)
    near_anomaly = full_labels.copy()
    near_anomaly[:-1] |= full_labels[1:]
    near_anomaly[1:] |= full_labels[:-1]
    near_count = np.count_nonzero(false_positives & near_anomaly[indices])
    alert_count = np.count_nonzero(alerts)
    print(f"{split_name} lagged AE alerts: {alert_count}.")
    if alternate_threshold is not None:
        print(
            f"{split_name} endpoint true positives: {np.count_nonzero(alerts & labels)}."
        )
    print(
        f"{split_name} endpoint false positives: {np.count_nonzero(false_positives)} total, "
        f"{near_count} within one event of a true anomaly (either direction)."
    )

    precision, recall, *_ = _comparison_cells(history_labels, ae_scores, threshold)
    print(
        "| Supporting label | Positive spans | Lagged AE alerts | Precision | Recall |"
    )
    print("| --- | ---: | ---: | ---: | ---: |")
    print(
        f"| contains anomaly in history (past or target) | {np.count_nonzero(history_labels)} | "
        f"{alert_count} | {precision} | {recall} |"
    )


def main() -> None:
    """Run one of the training, validation, or test entry points."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser(
        "train", help="Fit on training and calibrate on validation."
    )
    train_parser.add_argument("--checkpoint", type=Path, required=True)
    train_parser.add_argument("--lag", type=int, default=LaggedConfig.lag)
    train_parser.add_argument("--hidden", type=int, default=LaggedConfig.hidden)
    train_parser.add_argument("--latent", type=int, default=LaggedConfig.latent)
    train_parser.add_argument("--epochs", type=int, default=LaggedConfig.epochs)
    train_parser.add_argument(
        "--learning-rate", type=float, default=LaggedConfig.learning_rate
    )
    train_parser.add_argument(
        "--training-seed", type=int, default=LaggedConfig.training_seed
    )
    for command, split in (("validate", "validation"), ("evaluate", "test")):
        report_parser = commands.add_parser(
            command, help=f"Report only on the {split} split."
        )
        report_parser.add_argument("--checkpoint", type=Path, required=True)
        output_options = report_parser.add_mutually_exclusive_group()
        output_options.add_argument(
            "--json",
            action="store_true",
            help="Emit full-precision endpoint metrics as JSON.",
        )
        output_options.add_argument(
            "--precision-70",
            action="store_true",
            help=(
                "Select the highest-recall threshold at 0.70 precision on validation. "
                "Evaluate on test only if selection succeeds."
            ),
        )
    args = parser.parse_args()

    if args.command == "train":
        config = LaggedConfig(
            lag=args.lag,
            hidden=args.hidden,
            latent=args.latent,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            training_seed=args.training_seed,
        )
        train(config, args.checkpoint)
    else:
        alternate_threshold = None
        if args.precision_70:
            alternate_threshold = validation_precision_cutoff(args.checkpoint)
            if alternate_threshold is None or args.command == "validate":
                return
        _report(
            args.checkpoint,
            "Validation" if args.command == "validate" else "Test",
            args.json,
            alternate_threshold=alternate_threshold,
        )


if __name__ == "__main__":
    main()
