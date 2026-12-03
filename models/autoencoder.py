"""Dense reconstruction model for flattened event windows."""

from torch import Tensor, nn


class Autoencoder(nn.Module):
    """Encode a 120-value window into eight values and reconstruct it."""

    def __init__(self, input_size: int = 120) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64), nn.ReLU(), nn.Linear(64, 8), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, input_size)
        )

    def forward(self, windows: Tensor) -> Tensor:
        """Reconstruct each input window in the batch."""
        return self.decoder(self.encoder(windows))


class LaggedAutoencoder(nn.Module):
    """Map a past-only context through a bottleneck to a current-event prediction."""

    def __init__(
        self, lag: int = 5, hidden: int = 32, latent: int = 4, feature_count: int = 2
    ) -> None:
        super().__init__()
        self.lag = lag
        self.feature_count = feature_count
        input_size = lag * feature_count
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, input_size)
        )

    def forward(self, context: Tensor) -> Tensor:
        """Return the full decoder output for each past-only context."""
        return self.decoder(self.encoder(context))

    def predict(self, context: Tensor) -> Tensor:
        """Pool decoder positions to predict the two features at the next event."""
        return self(context).reshape(-1, self.lag, self.feature_count).mean(dim=1)
