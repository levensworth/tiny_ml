from __future__ import annotations

from pathlib import Path

from tiny_ml.controller.run_lab import main
from tiny_ml.domain.ndp import SeedSpec
from tiny_ml.sim.dummy_engine import DummyNdpEngine
from tiny_ml.sim.html_replay import write_transport_html
from tiny_ml.sim.replay import record_transport_replay
from tiny_ml.sim.tasks.transport import N_AGENTS, TransportTask


def test_record_transport_replay_captures_reset_and_steps() -> None:
    replay = record_transport_replay(
        DummyNdpEngine(),
        TransportTask(),
        SeedSpec(n_nodes=1, embedding_dim=5),
        cycles=31,
        env_seed=0,
    )
    assert replay.skipped_undersized is False
    assert replay.n_nodes == 32
    assert len(replay.frames) >= 2
    first = replay.frames[0]
    assert first.step == 0
    assert len(first.agents) == N_AGENTS
    assert first.reward == 0.0
    assert replay.frames[-1].total_reward == replay.fitness


def test_write_transport_html_embeds_positions(tmp_path: Path) -> None:
    replay = record_transport_replay(
        DummyNdpEngine(),
        TransportTask(),
        SeedSpec(n_nodes=1, embedding_dim=5),
        cycles=31,
        env_seed=0,
    )
    path = write_transport_html(replay, tmp_path / "replay.html")
    html = path.read_text(encoding="utf-8")
    assert "Collective food transport" in html
    assert '"grid_size": 16' in html
    assert '"agents":' in html
    first_agent = replay.frames[0].agents[0]
    assert f"[{first_agent[0]}, {first_agent[1]}]" in html


def test_run_lab_render_writes_html_without_opening_browser(tmp_path: Path) -> None:
    path = tmp_path / "lab_replay.html"
    exit_code = main(
        [
            "--task",
            "transport",
            "--cycles",
            "29",
            "--embedding-dim",
            "5",
            "--seed",
            "0",
            "--generations",
            "1",
            "--popsize",
            "2",
            "--render",
            "--no-open",
            "--render-path",
            str(path),
        ]
    )
    assert exit_code == 0
    assert path.exists()
    assert "Collective food transport" in path.read_text(encoding="utf-8")
