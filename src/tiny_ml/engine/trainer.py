from __future__ import annotations

import math

import numpy as np

from tiny_ml.domain.ndp import Theta


def default_popsize(dimension: int) -> int:
    if dimension < 1:
        raise ValueError("dimension must be >= 1")
    return 4 + int(3 * math.log(dimension))


def recombination_weights(popsize: int) -> np.ndarray:
    if popsize < 2:
        raise ValueError("CMA-ES needs popsize >= 2")
    mu = popsize // 2
    raw = np.log(popsize / 2 + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
    return raw / raw.sum()


def expected_normal_length(dimension: int) -> float:
    n = float(dimension)
    return math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))


class CMAES:
    """Black-box search over NDP genomes.

    The trainer owns the search distribution. It draws candidate `theta`
    vectors and updates from `(theta, fitness)` pairs. It does not grow
    graphs or score tasks.
    """

    def __init__(
        self,
        mu: Theta,
        sigma: float,
        covariance: np.ndarray,
        popsize: int | None = None,
        min_sigma: float = 1e-12,
    ) -> None:
        if sigma <= 0.0:
            raise ValueError("sigma must be > 0")
        if min_sigma <= 0.0:
            raise ValueError("min_sigma must be > 0")

        mean = np.asarray(mu, dtype=float)
        if mean.ndim != 1 or mean.size < 1:
            raise ValueError("mu must be a non-empty 1-D genome")

        shape = np.asarray(covariance, dtype=float)
        if shape.shape != (mean.size, mean.size):
            raise ValueError("covariance must be square with size matching mu")

        self._dimension = int(mean.size)
        self._popsize = default_popsize(self._dimension) if popsize is None else popsize
        if self._popsize < 2:
            raise ValueError("CMA-ES needs popsize >= 2")

        self._mean = mean
        self._sigma = float(sigma)
        self._min_sigma = float(min_sigma)
        self._covariance = _symmetrize(shape)
        self._path_sigma = np.zeros(self._dimension, dtype=float)
        self._path_covariance = np.zeros(self._dimension, dtype=float)
        self._generation = 0
        self._best_theta = tuple(float(value) for value in mean)
        self._best_fitness = float("-inf")

        self._weights = recombination_weights(self._popsize)
        self._mu_eff = float(1.0 / np.sum(self._weights**2))
        self._c_sigma = (self._mu_eff + 2.0) / (self._dimension + self._mu_eff + 5.0)
        self._d_sigma = (
            1.0
            + 2.0
            * max(0.0, math.sqrt((self._mu_eff - 1.0) / (self._dimension + 1.0)) - 1.0)
            + self._c_sigma
        )
        self._c_c = (4.0 + self._mu_eff / self._dimension) / (
            self._dimension + 4.0 + 2.0 * self._mu_eff / self._dimension
        )
        self._c_1 = 2.0 / ((self._dimension + 1.3) ** 2 + self._mu_eff)
        self._c_mu = min(
            1.0 - self._c_1,
            2.0
            * (self._mu_eff - 2.0 + 1.0 / self._mu_eff)
            / ((self._dimension + 2.0) ** 2 + self._mu_eff),
        )
        self._chi_n = expected_normal_length(self._dimension)
        self._eigenvectors, self._axis_scales, self._inv_sqrt_covariance = (
            _decompose_covariance(self._covariance)
        )

    def update(self, scored_agents: list[tuple[Theta, float]]) -> None:
        if len(scored_agents) != self._popsize:
            raise ValueError(
                f"CMA-ES update needs {self._popsize} scored genomes, got {len(scored_agents)}"
            )

        ranked = sorted(scored_agents, key=lambda item: item[1], reverse=True)
        best_theta, best_fitness = ranked[0]
        if best_fitness >= self._best_fitness:
            self._best_theta = best_theta
            self._best_fitness = best_fitness

        elite = np.asarray([theta for theta, _fitness in ranked[: self._weights.size]], dtype=float)
        previous_mean = self._mean
        self._mean = self._weights @ elite
        mean_step = (self._mean - previous_mean) / self._sigma

        self._path_sigma = (1.0 - self._c_sigma) * self._path_sigma + math.sqrt(
            self._c_sigma * (2.0 - self._c_sigma) * self._mu_eff
        ) * (self._inv_sqrt_covariance @ mean_step)
        path_sigma_norm = float(np.linalg.norm(self._path_sigma))
        self._sigma *= math.exp(
            (self._c_sigma / self._d_sigma) * (path_sigma_norm / self._chi_n - 1.0)
        )
        self._sigma = max(self._sigma, self._min_sigma)

        self._generation += 1
        h_sigma = _heaviside_path(
            path_sigma_norm,
            generation=self._generation,
            c_sigma=self._c_sigma,
            chi_n=self._chi_n,
            dimension=self._dimension,
        )
        self._path_covariance = (1.0 - self._c_c) * self._path_covariance + h_sigma * math.sqrt(
            self._c_c * (2.0 - self._c_c) * self._mu_eff
        ) * mean_step

        elite_steps = (elite - previous_mean) / self._sigma
        rank_mu = np.zeros((self._dimension, self._dimension), dtype=float)
        for weight, step in zip(self._weights, elite_steps, strict=True):
            rank_mu += weight * np.outer(step, step)

        rank_one = np.outer(self._path_covariance, self._path_covariance)
        if h_sigma == 0.0:
            rank_one += self._c_c * (2.0 - self._c_c) * self._covariance

        self._covariance = _symmetrize(
            (1.0 - self._c_1 - self._c_mu) * self._covariance
            + self._c_1 * rank_one
            + self._c_mu * rank_mu
        )
        self._eigenvectors, self._axis_scales, self._inv_sqrt_covariance = (
            _decompose_covariance(self._covariance)
        )

    def get_best_agent(self) -> Theta:
        return self._best_theta

    def draw_new_agent(self) -> Theta:
        noise = np.random.normal(size=self._dimension)
        step = self._eigenvectors @ (self._axis_scales * noise)
        sample = self._mean + self._sigma * step
        return tuple(float(value) for value in sample)


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def _decompose_covariance(
    covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetrize(covariance))
    floor = max(float(np.max(eigenvalues)) * 1e-18, 1e-30)
    clipped = np.maximum(eigenvalues, floor)
    axis_scales = np.sqrt(clipped)
    inv_sqrt = eigenvectors @ np.diag(1.0 / axis_scales) @ eigenvectors.T
    repaired = eigenvectors @ np.diag(clipped) @ eigenvectors.T
    covariance[:, :] = _symmetrize(repaired)
    return eigenvectors, axis_scales, inv_sqrt


def _heaviside_path(
    path_sigma_norm: float,
    generation: int,
    c_sigma: float,
    chi_n: float,
    dimension: int,
) -> float:
    denom = math.sqrt(1.0 - (1.0 - c_sigma) ** (2 * generation))
    threshold = (1.4 + 2.0 / (dimension + 1.0)) * chi_n
    return 1.0 if path_sigma_norm / denom < threshold else 0.0
