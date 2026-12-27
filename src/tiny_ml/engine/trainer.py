from __future__ import annotations

import numpy as np

from tiny_ml.domain.ndp import Theta


class CMAES:
    """Black-box search over NDP genomes.

    The trainer owns the search distribution. It draws candidate `theta`
    vectors and updates from `(theta, fitness)` pairs. It does not grow
    graphs or score tasks.
    """

    _TOP_N_AGENTS = 10

    def __init__(self, mu: Theta, sigma: float, covariance: np.ndarray) -> None:
        self._mu = mu
        self._sigma = sigma
        self._covariance = covariance
        self._best_theta = mu
        self._best_fitness = float("-inf")

    def update(self, scored_agents: list[tuple[Theta, float]]) -> None:
        if not scored_agents:
            raise ValueError("CMA-ES update needs at least one scored genome")

        ranked = sorted(scored_agents, key=lambda item: item[1], reverse=True)
        best_theta, best_fitness = ranked[0]
        if best_fitness >= self._best_fitness:
            self._best_theta = best_theta
            self._best_fitness = best_fitness
        elite = [theta for theta, _fitness in ranked[: self._TOP_N_AGENTS]]
        matrix = np.asarray(elite, dtype=float)
        self._mu = tuple(float(value) for value in matrix.mean(axis=0))
        if matrix.shape[0] == 1:
            self._sigma = float(self._sigma)
            return
        self._sigma = float(np.mean(matrix.std(axis=0)))
        covariance = np.cov(matrix, rowvar=False)
        if covariance.ndim == 0:
            covariance = np.array([[float(covariance)]], dtype=float)
        self._covariance = np.asarray(covariance, dtype=float)

    def get_best_agent(self) -> Theta:
        return self._best_theta

    def draw_new_agent(self) -> Theta:
        sample = np.random.multivariate_normal(
            mean=np.asarray(self._mu, dtype=float),
            cov=self._covariance,
        )
        return tuple(float(value) for value in np.atleast_1d(sample))
