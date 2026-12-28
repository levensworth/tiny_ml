from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import numpy as np

from tiny_ml.domain.ndp import Genome, SeedSpec
from tiny_ml.engine.genome import layout_for_seed
from tiny_ml.engine.growth import NdpEngine
from tiny_ml.engine.trainer import CMAES
from tiny_ml.sim.harness import TaskHarness
from tiny_ml.sim.html_replay import write_transport_html
from tiny_ml.sim.replay import record_transport_replay
from tiny_ml.sim.tasks.cartpole import CartPoleTask
from tiny_ml.sim.tasks.transport import TransportTask
from tiny_ml.sim.tasks.xor import XorTask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train an NDP genome by growing graphs and scoring them."
    )
    parser.add_argument("--task", choices=("xor", "cartpole", "transport"), default="xor")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=1)
    parser.add_argument("--popsize", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument(
        "--render",
        action="store_true",
        help="write an HTML replay of the best transport episode",
    )
    parser.add_argument(
        "--render-path",
        type=Path,
        default=Path("transport_replay.html"),
        help="output path for the HTML replay",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="write the HTML replay without opening a browser",
    )
    args = parser.parse_args(argv)

    if args.generations < 1:
        raise ValueError("generations must be >= 1")
    if args.popsize < 2:
        raise ValueError("popsize must be >= 2")

    np.random.seed(args.seed)
    engine = NdpEngine()
    if args.task == "xor":
        task = XorTask()
    elif args.task == "cartpole":
        task = CartPoleTask()
    else:
        task = TransportTask()
    harness = TaskHarness()
    genome_size = _genome_size(engine, n_nodes=1, embedding_dim=args.embedding_dim)
    trainer = CMAES(
        mu=tuple(0.0 for _ in range(genome_size)),
        sigma=args.sigma,
        covariance=np.eye(genome_size),
        popsize=args.popsize,
    )

    try:
        best_fitness = float("-inf")
        for generation in range(args.generations):
            scored: list[tuple[tuple[float, ...], float]] = []
            for _ in range(args.popsize):
                theta = trainer.draw_new_agent()
                seed_spec = SeedSpec(
                    n_nodes=1,
                    embedding_dim=args.embedding_dim,
                    genome=Genome(theta=theta),
                )
                report = harness.evaluate(
                    engine,
                    task,
                    seed_spec,
                    args.cycles,
                    env_seed=args.seed,
                )

                # for trace in report.query_traces:
                #     print(
                #         trace.observation,
                #         "outputs=", trace.outputs,
                #         "action=", trace.action,
                #         "expected=", trace.expected,
                #         "reward=", trace.reward,
                #     )
                scored.append((theta, report.fitness))
                best_fitness = max(best_fitness, report.fitness)
            trainer.update(scored)
            mean_fitness = sum(fitness for _theta, fitness in scored) / len(scored)
            print(
                f"generation={generation} "
                f"mean_fitness={mean_fitness:.3f} "
                f"best_fitness={best_fitness:.3f}"
            )

            

        best_seed = SeedSpec(
            n_nodes=1,
            embedding_dim=args.embedding_dim,
            genome=Genome(theta=trainer.get_best_agent()),
        )
        best_report = harness.evaluate(
            engine,
            task,
            best_seed,
            args.cycles,
            env_seed=args.seed,
        )
        if args.render:
            if not isinstance(task, TransportTask):
                raise ValueError("--render is only supported for --task transport")
            replay = record_transport_replay(
                engine,
                task,
                best_seed,
                args.cycles,
                env_seed=args.seed,
            )
            html_path = write_transport_html(replay, args.render_path)
            print(f"wrote replay to {html_path.resolve()}")
            if not args.no_open:
                webbrowser.open(html_path.resolve().as_uri())
    finally:
        task.close()

    print(
        f"{best_report.task_name} fitness={best_report.fitness} "
        f"nodes={best_report.n_nodes} skipped={best_report.skipped_undersized}"
    )
    return 0


def _genome_size(engine: NdpEngine, n_nodes: int, embedding_dim: int) -> int:
    layout = layout_for_seed(
        SeedSpec(n_nodes=n_nodes, embedding_dim=embedding_dim),
        gnca_hidden_dim=engine._gnca_hidden_dim,
        replicator_hidden_dim=engine._replicator_hidden_dim,
        edge_weight_hidden_dim=engine._edge_weight_hidden_dim,
    )
    return layout.total_size


if __name__ == "__main__":
    raise SystemExit(main())
