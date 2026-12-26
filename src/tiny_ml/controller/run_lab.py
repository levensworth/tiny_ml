from __future__ import annotations

import argparse

from tiny_ml.domain.ndp import SeedSpec
from tiny_ml.sim.dummy_engine import DummyNdpEngine
from tiny_ml.sim.growth_lab import GrowthLab
from tiny_ml.sim.harness import TaskHarness
from tiny_ml.sim.tasks.cartpole import CartPoleTask
from tiny_ml.sim.tasks.xor import XorTask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect NDP growth and score a phenotype on XOR or CartPole."
    )
    parser.add_argument("--task", choices=("xor", "cartpole"), default="xor")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--engine",
        choices=("dummy",),
        default="dummy",
        help="Only the dummy engine is wired until the real NDP is implemented.",
    )
    args = parser.parse_args(argv)

    engine = DummyNdpEngine()
    seed_spec = SeedSpec(n_nodes=1, embedding_dim=args.embedding_dim)
    lab = GrowthLab()
    development = lab.develop(engine, seed_spec, args.cycles)
    final = development.snapshots[-1]
    print(
        f"grew {final.n_nodes} nodes and {final.n_edges} edges "
        f"after {args.cycles} cycles"
    )

    task = XorTask() if args.task == "xor" else CartPoleTask()
    try:
        report = TaskHarness(lab).evaluate(
            engine,
            task,
            seed_spec,
            args.cycles,
            env_seed=args.seed,
        )
    finally:
        task.close()

    print(
        f"{report.task_name} fitness={report.fitness} "
        f"nodes={report.n_nodes} skipped={report.skipped_undersized}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
