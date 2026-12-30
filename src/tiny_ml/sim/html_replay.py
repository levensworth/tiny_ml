from __future__ import annotations

import json
from pathlib import Path

from tiny_ml.sim.replay import TransportReplay


def write_transport_html(replay: TransportReplay, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "grid_size": replay.grid_size,
        "nest": {
            "row": replay.nest_row,
            "col": replay.nest_col,
            "size": replay.nest_size,
        },
        "fitness": replay.fitness,
        "n_nodes": replay.n_nodes,
        "skipped_undersized": replay.skipped_undersized,
        "frames": [
            {
                "step": frame.step,
                "agents": [list(position) for position in frame.agents],
                "food": [list(position) for position in frame.food],
                "delivered": list(frame.delivered),
                "reward": frame.reward,
                "total_reward": frame.total_reward,
            }
            for frame in replay.frames
        ],
    }
    path.write_text(_HTML_PAGE.replace("__REPLAY_JSON__", json.dumps(payload)), encoding="utf-8")
    return path


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Collective food transport</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #111418;
      --panel: #1b2128;
      --text: #e8edf2;
      --muted: #9aa7b5;
      --wall: #2c3540;
      --floor: #151a20;
      --nest: #1f4d3a;
      --agent: #5aa7ff;
      --food: #f0b429;
      --delivered: #3ecf8e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    main {
      max-width: 920px;
      margin: 0 auto;
      padding: 24px;
    }
    h1 { font-size: 1.4rem; margin: 0 0 8px; }
    p { color: var(--muted); margin: 0 0 16px; }
    .layout {
      display: grid;
      grid-template-columns: minmax(280px, 480px) 1fr;
      gap: 20px;
    }
    .board {
      display: grid;
      gap: 2px;
      background: var(--panel);
      padding: 8px;
      border-radius: 12px;
    }
    .cell {
      aspect-ratio: 1;
      border-radius: 3px;
      background: var(--floor);
      position: relative;
    }
    .cell.wall { background: var(--wall); }
    .cell.nest { background: var(--nest); }
    .token {
      position: absolute;
      inset: 18%;
      border-radius: 999px;
    }
    .token.agent { background: var(--agent); }
    .token.food { background: var(--food); border-radius: 3px; inset: 22%; }
    .token.delivered { background: var(--delivered); }
    .panel {
      background: var(--panel);
      border-radius: 12px;
      padding: 16px;
    }
    .stats { display: grid; gap: 8px; margin-bottom: 16px; }
    .stats strong { color: var(--text); }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    button, input[type="range"] { accent-color: var(--agent); }
    button {
      background: #2a3440;
      color: var(--text);
      border: 0;
      border-radius: 8px;
      padding: 8px 12px;
      cursor: pointer;
    }
    .legend { display: grid; gap: 6px; color: var(--muted); font-size: 0.92rem; }
    .swatch {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 6px;
    }
    @media (max-width: 760px) {
      .layout { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main>
    <h1>Collective food transport</h1>
    <p id="subtitle">Shared NDP brain replay</p>
    <div class="layout">
      <div id="board" class="board"></div>
      <div class="panel">
        <div class="stats">
          <div>Step: <strong id="step">0</strong></div>
          <div>Step reward: <strong id="reward">0.00</strong></div>
          <div>Total reward: <strong id="total">0.00</strong></div>
          <div>Food in nest: <strong id="delivered">0</strong></div>
          <div>Fitness: <strong id="fitness">0.00</strong></div>
          <div>Nodes: <strong id="nodes">0</strong></div>
        </div>
        <div class="controls">
          <button id="prev" type="button">Prev</button>
          <button id="play" type="button">Play</button>
          <button id="next" type="button">Next</button>
        </div>
        <label>
          Frame
          <input id="slider" type="range" min="0" max="0" value="0" style="width: 100%;" />
        </label>
        <label>
          Speed
          <input id="speed" type="range" min="1" max="12" value="4" style="width: 100%;" />
        </label>
        <div class="legend">
          <div><span class="swatch" style="background: var(--agent);"></span>Agent</div>
          <div><span class="swatch" style="background: var(--food);"></span>Food</div>
          <div><span class="swatch" style="background: var(--delivered);"></span>Delivered food</div>
          <div><span class="swatch" style="background: var(--nest);"></span>Nest</div>
          <div><span class="swatch" style="background: var(--wall);"></span>Wall</div>
        </div>
      </div>
    </div>
  </main>
  <script>
    const replay = __REPLAY_JSON__;
    const board = document.getElementById("board");
    const slider = document.getElementById("slider");
    const playButton = document.getElementById("play");
    const size = replay.grid_size;
    let index = 0;
    let timer = null;

    document.getElementById("fitness").textContent = replay.fitness.toFixed(3);
    document.getElementById("nodes").textContent = String(replay.n_nodes);
    if (replay.skipped_undersized) {
      document.getElementById("subtitle").textContent =
        "Graph was undersized, so the flock was not simulated.";
    }

    board.style.gridTemplateColumns = `repeat(${size}, 1fr)`;
    for (let i = 0; i < size * size; i += 1) {
      const cell = document.createElement("div");
      cell.className = "cell";
      board.appendChild(cell);
    }

    function inNest(row, col) {
      return row >= replay.nest.row && row < replay.nest.row + replay.nest.size
        && col >= replay.nest.col && col < replay.nest.col + replay.nest.size;
    }

    function isWall(row, col) {
      return row === 0 || col === 0 || row === size - 1 || col === size - 1;
    }

    function render(frameIndex) {
      index = Math.max(0, Math.min(frameIndex, Math.max(replay.frames.length - 1, 0)));
      slider.max = String(Math.max(replay.frames.length - 1, 0));
      slider.value = String(index);
      const cells = board.children;
      for (let row = 0; row < size; row += 1) {
        for (let col = 0; col < size; col += 1) {
          const cell = cells[row * size + col];
          cell.className = "cell";
          cell.replaceChildren();
          if (isWall(row, col)) cell.classList.add("wall");
          else if (inNest(row, col)) cell.classList.add("nest");
        }
      }
      const frame = replay.frames[index];
      if (!frame) {
        document.getElementById("step").textContent = "0";
        return;
      }
      frame.agents.forEach(([row, col]) => {
        const token = document.createElement("div");
        token.className = "token agent";
        cells[row * size + col].appendChild(token);
      });
      frame.food.forEach(([row, col], foodIndex) => {
        const token = document.createElement("div");
        token.className = frame.delivered[foodIndex] ? "token food delivered" : "token food";
        cells[row * size + col].appendChild(token);
      });
      const deliveredCount = frame.delivered.filter(Boolean).length;
      document.getElementById("step").textContent = String(frame.step);
      document.getElementById("reward").textContent = frame.reward.toFixed(2);
      document.getElementById("total").textContent = frame.total_reward.toFixed(2);
      document.getElementById("delivered").textContent =
        `${deliveredCount} / ${frame.food.length}`;
    }

    function stop() {
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
      playButton.textContent = "Play";
    }

    function play() {
      if (replay.frames.length === 0) return;
      stop();
      playButton.textContent = "Pause";
      const delay = Math.round(1000 / Number(document.getElementById("speed").value));
      timer = setInterval(() => {
        if (index >= replay.frames.length - 1) {
          stop();
          return;
        }
        render(index + 1);
      }, delay);
    }

    document.getElementById("prev").addEventListener("click", () => {
      stop();
      render(index - 1);
    });
    document.getElementById("next").addEventListener("click", () => {
      stop();
      render(index + 1);
    });
    playButton.addEventListener("click", () => {
      if (timer === null) play();
      else stop();
    });
    slider.addEventListener("input", () => {
      stop();
      render(Number(slider.value));
    });
    document.getElementById("speed").addEventListener("input", () => {
      if (timer !== null) play();
    });
    render(0);
  </script>
</body>
</html>
"""
