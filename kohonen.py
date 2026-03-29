"""
kohonen.py — Self-Organising Map (Kohonen Network) from scratch.

No external ML libraries are used for the algorithm itself.
Only numpy is used for vectorised math.

Algorithm steps per training iteration
---------------------------------------
1.  Pick a random input vector x from the dataset.
2.  Find the Best Matching Unit (BMU): the neuron whose weight
    vector is closest to x by Euclidean distance.
3.  Compute the neighbourhood influence h(t) for every neuron
    using a Gaussian function centred on the BMU.
4.  Update every neuron's weights:
        w(t+1) = w(t) + lr(t) * h(t) * (x - w(t))
5.  Decay the learning rate and neighbourhood radius over time.
"""

import numpy as np


class KohonenSOM:
    """
    Self-Organising Map on a 2-D rectangular grid.

    Parameters
    ----------
    grid_x, grid_y : int
        Width and height of the neuron grid.
    input_len : int
        Dimensionality of each input vector.
    sigma_start : float
        Initial neighbourhood radius (defaults to half the largest grid dim).
    sigma_end : float
        Minimum neighbourhood radius at the end of training.
    lr_start : float
        Initial learning rate.
    lr_end : float
        Minimum learning rate at the end of training.
    random_seed : int | None
        Seed for reproducibility.
    """

    def __init__(
        self,
        grid_x: int,
        grid_y: int,
        input_len: int,
        sigma_start: float | None = None,
        sigma_end: float = 0.1,
        lr_start: float = 0.5,
        lr_end: float = 0.01,
        random_seed: int | None = 42,
    ):
        self.grid_x = int(grid_x)
        self.grid_y = int(grid_y)
        self.input_len = int(input_len)
        self.sigma_start = float(sigma_start or max(grid_x, grid_y) / 2.0)
        self.sigma_end = float(sigma_end)
        self.lr_start = float(lr_start)
        self.lr_end = float(lr_end)

        self._rng = np.random.default_rng(random_seed)

        # Weight matrix: shape (grid_x, grid_y, input_len)
        # Initialised to small random values in [0, 1].
        self.weights = self._rng.random((grid_x, grid_y, input_len)).astype(np.float32)

        # Pre-compute (x, y) coordinate arrays for every neuron.
        # Shape: (grid_x, grid_y, 2) — used when computing distances
        # between the BMU and all other neurons on the grid.
        gx, gy = np.meshgrid(np.arange(grid_x), np.arange(grid_y), indexing="ij")
        self._grid_coords = np.stack([gx, gy], axis=-1).astype(np.float32)

    # ------------------------------------------------------------------
    # Core algorithm helpers
    # ------------------------------------------------------------------

    def _learning_rate(self, t: int, total: int) -> float:
        """
        Exponential decay from lr_start to lr_end over `total` steps.

            lr(t) = lr_start * (lr_end / lr_start) ^ (t / total)
        """
        return self.lr_start * (self.lr_end / self.lr_start) ** (t / total)

    def _sigma(self, t: int, total: int) -> float:
        """
        Exponential decay of neighbourhood radius from sigma_start to sigma_end.
        """
        return self.sigma_start * (self.sigma_end / self.sigma_start) ** (t / total)

    def winner(self, x: np.ndarray) -> tuple[int, int]:
        """
        Return the (i, j) grid index of the Best Matching Unit for input x.

        BMU = argmin over all neurons of  ||x - w_ij||_2
        """
        # Squared Euclidean distance to every neuron — shape (grid_x, grid_y)
        diff = self.weights - x          # broadcast: (gx, gy, D) - (D,)
        dist_sq = (diff * diff).sum(-1)  # (gx, gy)
        idx = int(dist_sq.argmin())
        return divmod(idx, self.grid_y)  # (row, col)

    def _neighbourhood(self, bmu: tuple[int, int], sigma: float) -> np.ndarray:
        """
        Gaussian neighbourhood function centred on the BMU.

            h_ij(t) = exp( -||r_bmu - r_ij||^2 / (2 * sigma(t)^2) )

        Returns an (grid_x, grid_y) array of influence values in (0, 1].
        """
        bmu_coord = np.array(bmu, dtype=np.float32)           # (2,)
        # _grid_coords is (gx, gy, 2); bmu_coord broadcasts to (1, 1, 2)
        d_sq = ((self._grid_coords - bmu_coord) ** 2).sum(-1) # (gx, gy)
        return np.exp(-d_sq / (2.0 * sigma ** 2))             # (gx, gy)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, data: np.ndarray, iterations: int, verbose: bool = True) -> None:
        """
        Train the SOM on `data` for `iterations` random-sample steps.

        Parameters
        ----------
        data : np.ndarray, shape (N, input_len)
        iterations : int
            Total number of weight-update steps.
        verbose : bool
            Print progress every 10 %.
        """
        data = np.asarray(data, dtype=np.float32)
        n_samples = len(data)
        log_every = max(1, iterations // 10)

        for t in range(iterations):
            # ── Step 1: pick a random sample ──────────────────────────
            x = data[self._rng.integers(n_samples)]

            # ── Step 2: find BMU ──────────────────────────────────────
            bmu = self.winner(x)

            # ── Step 3: compute neighbourhood influence ───────────────
            sigma = self._sigma(t, iterations)
            h = self._neighbourhood(bmu, sigma)   # (gx, gy)

            # ── Step 4: update weights ────────────────────────────────
            #  w += lr * h * (x - w)
            #  h needs shape (gx, gy, 1) to broadcast over input_len
            lr = self._learning_rate(t, iterations)
            influence = lr * h[:, :, np.newaxis]  # (gx, gy, 1)
            self.weights += influence * (x - self.weights)

            if verbose and (t + 1) % log_every == 0:
                pct = int(100 * (t + 1) / iterations)
                print(f"  Training: {pct}%  (lr={lr:.4f}, σ={sigma:.3f})")

    def train_batch(self, data: np.ndarray, epochs: int, verbose: bool = True) -> None:
        """
        Batch variant: each epoch processes every sample once in a shuffled order.
        Equivalent to train() with iterations = epochs * len(data).
        """
        total = epochs * len(data)
        t = 0
        data = np.asarray(data, dtype=np.float32)
        log_every = max(1, total // 10)

        for epoch in range(epochs):
            indices = self._rng.permutation(len(data))
            for idx in indices:
                x = data[idx]
                bmu = self.winner(x)
                sigma = self._sigma(t, total)
                h = self._neighbourhood(bmu, sigma)
                lr = self._learning_rate(t, total)
                self.weights += lr * h[:, :, np.newaxis] * (x - self.weights)
                t += 1
                if verbose and t % log_every == 0:
                    print(f"  Epoch {epoch+1}/{epochs} — {int(100*t/total)}%")

    # ------------------------------------------------------------------
    # Mapping helpers
    # ------------------------------------------------------------------

    def map_data(self, data: np.ndarray) -> list[tuple[int, int]]:
        """Return the BMU (i, j) for every row in data."""
        return [self.winner(x) for x in np.asarray(data, dtype=np.float32)]

    def quantisation_error(self, data: np.ndarray) -> float:
        """
        Mean Euclidean distance between each sample and its BMU weight vector.
        Lower is better — measures how well the map represents the data.
        """
        data = np.asarray(data, dtype=np.float32)
        total = 0.0
        for x in data:
            i, j = self.winner(x)
            total += float(np.linalg.norm(x - self.weights[i, j]))
        return total / len(data)

    def topographic_error(self, data: np.ndarray) -> float:
        """
        Fraction of samples whose two closest neurons are NOT neighbours on the grid.
        Lower is better — measures how well the topology is preserved.
        """
        data = np.asarray(data, dtype=np.float32)
        errors = 0
        for x in data:
            diff = self.weights - x
            dist_sq = (diff * diff).sum(-1).ravel()
            top2 = np.argpartition(dist_sq, 2)[:2]
            r1, c1 = divmod(int(top2[0]), self.grid_y)
            r2, c2 = divmod(int(top2[1]), self.grid_y)
            if abs(r1 - r2) > 1 or abs(c1 - c2) > 1:
                errors += 1
        return errors / len(data)