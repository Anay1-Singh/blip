"""Train, calibrate, and evaluate Blip's dense autoencoder on CPU."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader

from baselines.metrics import classification_metrics, roc_auc
from baselines.rolling_zscore import rolling_zscore
from models.autoencoder import Autoencoder
from models.windows import Windows, build_windows, split_events
from simulator.generate import generate_events

FEATURES = ("feature_a", "feature_b")
ANOMALY_TYPES = ("spike", "level_shift", "correlation_break")
BASELINE_WINDOW = 60
BASELINE_THRESHOLD = 3.0
DEVICE = torch.device("cpu")


@dataclass(frozen=True)
class TrainConfig:
    """Dataset and training settings stored with the model."""

    length: int = 10_080
    anomaly_rate: float = 0.02
    seed: int = 42
    window_size: int = 60
    batch_size: int = 128
    learning_rate: float = 1e-3
    max_epochs: int = 30
    patience: int = 5


@dataclass(frozen=True)
class Normalizer:
    """Training feature means and population standard deviations."""

    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, features: pd.DataFrame) -> "Normalizer":
        """Fit one mean and standard deviation per training feature."""
        if features.empty:
            raise ValueError("training split must contain rows")
        std = features.std(ddof=0)
        return cls(features.mean().tolist(), std.mask(std == 0, 1.0).tolist())

    def transform(
        self, features: pd.DataFrame | NDArray[np.floating]
    ) -> NDArray[np.float32]:
        """Apply the saved statistics in feature order."""
        values = features.to_numpy() if isinstance(features, pd.DataFrame) else features
        return ((values - self.mean) / self.std).astype(np.float32)


def _split_windows(
    events: pd.DataFrame,
    features: tuple[str, ...],
    normalizer: Normalizer,
    window_size: int,
) -> Windows:
    return build_windows(
        normalizer.transform(events[list(features)]),
        events["is_anomaly"].to_numpy(dtype=bool),
        window_size,
    )


def calibrate_threshold(
    validation_scores: NDArray[np.floating], validation_windows: Windows
) -> float:
    """Take the 99th percentile of scores from entirely normal validation windows."""
    normal_scores = validation_scores[validation_windows.entirely_normal]
    if normal_scores.size == 0:
        raise ValueError("validation must have an entirely normal window")
    return float(np.percentile(normal_scores, 99))


@torch.inference_mode()
def reconstruction_scores(
    model: Autoencoder, windows: NDArray[np.float32], batch_size: int
) -> NDArray[np.float32]:
    """Calculate mean squared error across the values of each window."""
    model.eval()
    scores = [
        (model(batch) - batch).square().mean(dim=1).numpy()
        for batch in DataLoader(torch.from_numpy(windows), batch_size=batch_size)
    ]
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


@torch.inference_mode()
def reconstruction_feature_errors(
    model: Autoencoder,
    windows: NDArray[np.float32],
    batch_size: int,
    feature_count: int,
) -> NDArray[np.float32]:
    """Return each feature's mean squared reconstruction error across the window."""
    model.eval()
    errors = [
        (model(batch) - batch)
        .square()
        .reshape(len(batch), -1, feature_count)
        .mean(dim=1)
        .numpy()
        for batch in DataLoader(torch.from_numpy(windows), batch_size=batch_size)
    ]
    return (
        np.concatenate(errors) if errors else np.empty((0, feature_count), np.float32)
    )


def _fit_score_calibration(
    model: Autoencoder,
    train_windows: Windows,
    validation_windows: Windows,
    batch_size: int,
    feature_count: int,
) -> dict:
    train_errors = reconstruction_feature_errors(
        model, train_windows.values, batch_size, feature_count
    )
    if not len(train_errors):
        raise ValueError("training must have a complete window to fit score statistics")
    error_mean = train_errors.mean(axis=0, dtype=np.float64)
    error_std = train_errors.std(axis=0, dtype=np.float64)
    error_std[error_std == 0] = 1.0

    validation_errors = reconstruction_feature_errors(
        model, validation_windows.values, batch_size, feature_count
    )
    normalized = (validation_errors - error_mean) / error_std
    return {
        "error_mean": error_mean.tolist(),
        "error_std": error_std.tolist(),
        "error_fit_count": len(train_errors),
        "calibration_count": int(validation_windows.entirely_normal.sum()),
        "threshold": calibrate_threshold(normalized.sum(axis=1), validation_windows),
        "raw_threshold": calibrate_threshold(
            validation_errors.sum(axis=1), validation_windows
        ),
    }


def _print_validation_calibration(calibration: dict) -> None:
    print(
        f"Validation calibration: {calibration['calibration_count']} entirely normal "
        f"windows for both scores. Raw-sum AE p99 {calibration['raw_threshold']:.6f}, "
        f"normalized AE p99 {calibration['threshold']:.6f}."
    )


def _fit_autoencoder(
    train_windows: Windows, validation_windows: Windows, config: TrainConfig
) -> Autoencoder:
    train_values = train_windows.values[train_windows.entirely_normal]
    validation_values = validation_windows.values[validation_windows.entirely_normal]
    if not len(train_values) or not len(validation_values):
        raise ValueError("training and validation each need a wholly normal window")

    model = Autoencoder(train_values.shape[1]).to(DEVICE)
    train_batches = DataLoader(
        torch.from_numpy(train_values), batch_size=config.batch_size, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.MSELoss()
    best_loss = float("inf")
    best_weights = deepcopy(model.state_dict())
    stale_epochs = 0
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        for batch in train_batches:
            optimizer.zero_grad()
            loss = loss_function(model(batch), batch)
            loss.backward()
            optimizer.step()
        validation_loss = float(
            reconstruction_scores(model, validation_values, config.batch_size).mean()
        )
        print(f"Epoch {epoch:02d}  validation MSE {validation_loss:.6f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_weights = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    model.load_state_dict(best_weights)
    return model


def train(config: TrainConfig, checkpoint_path: Path) -> None:
    """Train on the first split and save weights and validation calibration."""
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    events = generate_events(config.length, config.anomaly_rate, config.seed)
    train_events, validation_events, _ = split_events(events)
    normalizer = Normalizer.fit(train_events[list(FEATURES)])
    train_windows = _split_windows(
        train_events, FEATURES, normalizer, config.window_size
    )
    validation_windows = _split_windows(
        validation_events, FEATURES, normalizer, config.window_size
    )
    model = _fit_autoencoder(train_windows, validation_windows, config)
    calibration = _fit_score_calibration(
        model, train_windows, validation_windows, config.batch_size, len(FEATURES)
    )
    torch.save(
        {
            "model_state": model.state_dict(),
            "features": FEATURES,
            "normalizer": asdict(normalizer),
            "config": asdict(config),
            **calibration,
        },
        checkpoint_path,
    )
    _print_validation_calibration(calibration)
    print(f"Saved {checkpoint_path}.")


def _load_checkpoint(checkpoint_path: Path) -> tuple[dict, TrainConfig, Autoencoder]:
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    config = TrainConfig(**checkpoint["config"])
    model = Autoencoder(config.window_size * len(checkpoint["features"])).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint, config, model


def recalibrate(checkpoint_path: Path, output_path: Path) -> None:
    """Copy a checkpoint with the fitted feature error statistics and both thresholds."""
    checkpoint, config, model = _load_checkpoint(checkpoint_path)
    events = generate_events(config.length, config.anomaly_rate, config.seed)
    train_events, validation_events, _ = split_events(events)
    features = checkpoint["features"]
    normalizer = Normalizer(**checkpoint["normalizer"])
    train_windows = _split_windows(
        train_events, features, normalizer, config.window_size
    )
    validation_windows = _split_windows(
        validation_events, features, normalizer, config.window_size
    )
    calibration = _fit_score_calibration(
        model, train_windows, validation_windows, config.batch_size, len(features)
    )
    with output_path.open("xb") as output:
        torch.save({**checkpoint, **calibration}, output)

    if "raw_threshold" in checkpoint:
        print("Saved calibration before recalibration:")
        _print_validation_calibration(checkpoint)
    else:
        previous_count = checkpoint.get(
            "calibration_count", int(validation_windows.normal_end.sum())
        )
        print(
            f"Previous validation calibration: {previous_count} windows, "
            f"joint MSE p99 {checkpoint['threshold']:.6f}."
        )
    _print_validation_calibration(calibration)
    print(f"Saved {output_path}.")


def _comparison_cells(
    labels: NDArray[np.bool_], scores: NDArray[np.floating], threshold: float
) -> list[str]:
    if not labels.any():
        return ["N/A"] * 4

    metrics = classification_metrics(labels, scores, threshold)
    values = [*metrics.values(), roc_auc(labels, scores)]
    return ["N/A" if value is None else f"{value:.4f}" for value in values]


def _print_comparison(
    groups: dict[str, NDArray[np.bool_]],
    labels: NDArray[np.bool_],
    methods: tuple[tuple[str, NDArray[np.floating], float], ...],
) -> None:
    columns = [
        f"{method} {metric}"
        for method, _, _ in methods
        for metric in ("precision", "recall", "F1", "ROC-AUC")
    ]
    print(f"| Group | {' | '.join(columns)} |")
    print("| --- |" + " ---: |" * len(columns))
    for group, mask in groups.items():
        cells = [
            cell
            for _, scores, threshold in methods
            for cell in _comparison_cells(labels[mask], scores[mask], threshold)
        ]
        print(f"| {group} | {' | '.join(cells)} |")


def _print_score_summary(
    labels: NDArray[np.bool_],
    ae_scores: NDArray[np.float64],
    baseline_scores: NDArray[np.float64],
) -> None:
    print("Score summary on shared test rows:")
    print("| Method | Events | Min | Median | P95 | P99 | Max |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    quantiles = np.array([0, 0.50, 0.95, 0.99, 1])
    for method, scores in (("Normalized AE", ae_scores), ("Z-score", baseline_scores)):
        for group, mask in (("Normal", ~labels), ("Anomalous", labels)):
            group_scores = np.sort(scores[mask])
            cells = ["N/A"] * len(quantiles)
            if len(group_scores):
                # Linear interpolation also handles infinite z-scores.
                summary = np.interp(
                    quantiles * (len(group_scores) - 1),
                    np.arange(len(group_scores)),
                    group_scores,
                )
                cells = [f"{value:.6f}" for value in summary]
            print(f"| {method} | {group} | {' | '.join(cells)} |")


def evaluate(checkpoint_path: Path) -> None:
    """Regenerate the saved test split and compare both detectors on shared rows."""
    checkpoint, config, model = _load_checkpoint(checkpoint_path)
    if "raw_threshold" not in checkpoint:
        raise ValueError(
            "This checkpoint needs feature-error calibration. Run "
            "python -m models.train recalibrate --checkpoint ... --output ... "
            "and evaluate the new checkpoint."
        )
    features = checkpoint["features"]
    threshold = checkpoint["threshold"]

    events = generate_events(config.length, config.anomaly_rate, config.seed)
    _, _, test_events = split_events(events)
    test_windows = _split_windows(
        test_events,
        features,
        Normalizer(**checkpoint["normalizer"]),
        config.window_size,
    )
    shared_rows = test_windows.end_rows >= BASELINE_WINDOW
    row_indices = test_windows.end_rows[shared_rows]
    if not len(row_indices):
        raise ValueError("test split must have rows scored by both methods")
    errors = reconstruction_feature_errors(
        model, test_windows.values[shared_rows], config.batch_size, len(features)
    )
    normalized = (errors - checkpoint["error_mean"]) / checkpoint["error_std"]
    ae_scores = normalized.sum(axis=1)
    raw_scores = errors.sum(axis=1)
    baseline_scores = rolling_zscore(
        test_events[list(features)], BASELINE_WINDOW
    ).to_numpy()[row_indices]
    scored_events = test_events.iloc[row_indices]
    labels = ~test_windows.normal_end[shared_rows]
    history_labels = ~test_windows.entirely_normal[shared_rows]
    anomaly_types = scored_events["anomaly_type"].to_numpy()
    groups = {"Overall": np.ones(len(labels), dtype=bool)}
    groups.update({name: ~labels | (anomaly_types == name) for name in ANOMALY_TYPES})

    level_shifts = test_events["anomaly_type"].eq("level_shift").sum()
    scored_level_shifts = np.count_nonzero(anomaly_types == "level_shift")
    print(
        f"Full chronological test split: {len(test_events)} rows, "
        f"{level_shifts} level_shift events ({scored_level_shifts} scored)."
    )
    _print_validation_calibration(checkpoint)
    print(f"Endpoint-label comparison on {len(labels)} rows scored by both methods.")
    normalized_method = ("Normalized AE", ae_scores, threshold)
    _print_comparison(
        groups,
        labels,
        (normalized_method, ("Z-score", baseline_scores, BASELINE_THRESHOLD)),
    )

    alerts = ae_scores >= threshold
    alert_count = np.count_nonzero(alerts)
    false_positives = alerts & ~labels
    clean_false_positives = np.count_nonzero(false_positives & ~history_labels)
    contaminated_false_positives = np.count_nonzero(false_positives & history_labels)
    print(f"Normalized AE alerts at saved threshold {threshold:.6f}: {alert_count}.")
    print(
        f"Endpoint false positives: {clean_false_positives} with clean history and "
        f"{contaminated_false_positives} with contaminated history."
    )

    print("Window-label diagnostic at the same normalized AE threshold:")
    history_precision, history_recall, *_ = _comparison_cells(
        history_labels, ae_scores, threshold
    )
    print("| Label | Positive windows | AE alerts | AE precision | AE recall |")
    print("| --- | ---: | ---: | ---: | ---: |")
    print(
        f"| contains anomaly in history | {np.count_nonzero(history_labels)} | "
        f"{alert_count} | {history_precision} | {history_recall} |"
    )

    print("Raw-sum and normalized AE comparison on the same endpoint labels:")
    _print_comparison(
        groups,
        labels,
        (("Raw-sum AE", raw_scores, checkpoint["raw_threshold"]), normalized_method),
    )

    print("Absolute feature error shares on the shared test rows:")
    print(f"| Score | {' | '.join(features)} |")
    print("| --- |" + " ---: |" * len(features))
    for method, components in (("Raw-sum AE", errors), ("Normalized AE", normalized)):
        totals = np.abs(components).sum(axis=0, dtype=np.float64)
        total = totals.sum()
        shares = [f"{value / total:.2%}" if total else "N/A" for value in totals]
        print(f"| {method} | {' | '.join(shares)} |")

    if not alert_count:
        _print_score_summary(labels, ae_scores, baseline_scores)
    print("Milestone 1 baseline metrics used the full series.")


def main() -> None:
    """Run the training, recalibration, or evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train and save an autoencoder.")
    train_parser.add_argument("--checkpoint", type=Path, default=Path("autoencoder.pt"))
    train_parser.add_argument("--length", type=int, default=TrainConfig.length)
    train_parser.add_argument(
        "--anomaly-rate", type=float, default=TrainConfig.anomaly_rate
    )
    train_parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    recalibrate_parser = commands.add_parser(
        "recalibrate",
        help="Save a checkpoint copy with feature-error statistics and thresholds.",
    )
    recalibrate_parser.add_argument("--checkpoint", type=Path, required=True)
    recalibrate_parser.add_argument("--output", type=Path, required=True)
    evaluate_parser = commands.add_parser(
        "evaluate", help="Compare on held-out test rows."
    )
    evaluate_parser.add_argument(
        "--checkpoint", type=Path, default=Path("autoencoder.pt")
    )
    args = parser.parse_args()

    if args.command == "train":
        train(TrainConfig(args.length, args.anomaly_rate, args.seed), args.checkpoint)
    elif args.command == "recalibrate":
        recalibrate(args.checkpoint, args.output)
    else:
        evaluate(args.checkpoint)


if __name__ == "__main__":
    main()
