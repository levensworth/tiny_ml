from __future__ import annotations

from tiny_ml.controller.run_lab import main


def test_run_lab_trains_one_xor_generation_through_the_harness() -> None:
    exit_code = main(
        [
            "--task",
            "xor",
            "--cycles",
            "4",
            "--embedding-dim",
            "1",
            "--seed",
            "0",
            "--generations",
            "1",
            "--popsize",
            "2",
        ]
    )
    assert exit_code == 0
