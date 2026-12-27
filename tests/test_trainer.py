from __future__ import annotations

import numpy as np

from tiny_ml.engine.trainer import CMAES, default_popsize, recombination_weights


def test_default_popsize_and_recombination_weights_follow_cma_defaults() -> None:
    assert default_popsize(150) == 4 + int(3 * np.log(150))
    weights = recombination_weights(8)
    assert weights.shape == (4,)
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights[:-1] >= weights[1:])


def test_cmaes_keeps_full_rank_sampling_after_the_first_update() -> None:
    dimension = 20
    popsize = 8
    trainer = CMAES(
        mu=tuple(0.0 for _ in range(dimension)),
        sigma=1.0,
        covariance=np.eye(dimension),
        popsize=popsize,
    )
    scored = []
    for index in range(popsize):
        theta = trainer.draw_new_agent()
        scored.append((theta, float(-index)))
    trainer.update(scored)

    samples = np.asarray([trainer.draw_new_agent() for _ in range(40)], dtype=float)
    centered = samples - samples.mean(axis=0)
    assert np.linalg.matrix_rank(centered, tol=1e-6) == dimension
    assert np.linalg.matrix_rank(trainer._covariance, tol=1e-8) == dimension


def test_cmaes_moves_the_mean_toward_better_genomes() -> None:
    trainer = CMAES(
        mu=(0.0, 0.0),
        sigma=0.5,
        covariance=np.eye(2),
        popsize=4,
    )
    scored = [
        ((1.0, 1.0), 4.0),
        ((0.8, 0.9), 3.0),
        ((-1.0, -1.0), 1.0),
        ((-0.5, 0.0), 0.0),
    ]
    trainer.update(scored)
    mean = np.asarray(trainer._mean, dtype=float)
    assert mean[0] > 0.0
    assert mean[1] > 0.0
    assert trainer.get_best_agent() == (1.0, 1.0)


def test_cmaes_improves_a_sphere_objective() -> None:
    dimension = 8
    target = np.full(dimension, 0.5)
    trainer = CMAES(
        mu=tuple(0.0 for _ in range(dimension)),
        sigma=0.6,
        covariance=np.eye(dimension),
        popsize=8,
    )
    np.random.seed(0)
    best = float("-inf")
    for _ in range(40):
        scored = []
        for _agent in range(8):
            theta = trainer.draw_new_agent()
            fitness = -float(np.sum((np.asarray(theta) - target) ** 2))
            scored.append((theta, fitness))
            best = max(best, fitness)
        trainer.update(scored)
    mean_error = float(np.linalg.norm(trainer._mean - target))
    assert best > -0.2
    assert mean_error < 0.3
