"""Run one frozen PPO policy episode in native ChaseGameCore; export offline HTML."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "code/agent_ppo/ckpt/model.ckpt-3713.pkl")
    parser.add_argument("--map", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-step", type=int)
    parser.add_argument("--gamecore-src", type=Path, default=Path(os.environ.get("CHASE_GAMECORE_SRC", ROOT.parent / "ChaseGameCore/src")))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_step is not None and not 1 <= args.max_step <= 2000:
        parser.error("--max-step must be between 1 and 2000")
    checkpoint = args.checkpoint.resolve(strict=True)
    gamecore_src = args.gamecore_src.resolve(strict=True)
    sys.path[:0] = [str(ROOT / "code"), str(ROOT), str(gamecore_src)]

    import numpy as np
    import torch
    from common_python.config.config_control import CONFIG

    CONFIG.wrapper_type = "none"
    from agent_ppo.agent import Agent
    from chase_gamecore import ChaseGameCore

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or ROOT / "dev/log/replays" / f"{stamp}-map{args.map:02d}-ckpt{checkpoint.stem}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rules = tomllib.loads((ROOT / "code/agent_ppo/conf/train_env_conf.toml").read_text(encoding="utf-8"))
    rules["env_conf"].update(map=[args.map], map_random=False)
    if args.max_step is not None:
        rules["env_conf"]["max_step"] = args.max_step
    map_dir = Path(os.environ.get("CHASE_MAP_DIR", ROOT / "assets/maps")).resolve(strict=True)
    map_path = map_dir / f"map_{args.map:02d}_coarse.npy"
    agent = Agent(device=torch.device("cpu"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    loaded = agent.model.load_state_dict(state, strict=True)
    agent.model.eval()
    print(f"Strict load: {loaded}; parameters={sum(p.numel() for p in agent.model.parameters())}", flush=True)
    env = ChaseGameCore(map_dir=map_dir)
    started = time.perf_counter()
    trace = []
    try:
        obs = env.reset(rules, seed=args.seed)
        agent.reset()
        obs_data, info = agent.observation_process(obs)
        initial_observation = obs
        initial_explored_ratio = float(agent.preprocessor.global_explored.mean())
        while not (obs["terminated"] or obs["truncated"]):
            act = agent.predict([obs_data])[0]
            action = agent.action_process(act, is_stochastic=False)
            env_reward, obs = env.step(action)
            obs_data, next_info = agent.observation_process(obs)
            trace.append({
                "observation": obs,
                "env_reward": env_reward,
                "shaping_reward": next_info["reward"],
                "policy": act.prob,
                "value": act.value,
                "metrics": next_info.get("metrics", {}),
                "explored_ratio": float(agent.preprocessor.global_explored.mean()),
            })
            info = next_info
            if len(trace) % 100 == 0:
                print(f"step={len(trace)} score={env.render_state()['score']:.2f}", flush=True)
        replay = env.replay_document()
    finally:
        env.close()
    elapsed = time.perf_counter() - started
    replay["frames"][0].update(observation=initial_observation, explored_ratio=initial_explored_ratio)
    assert len(replay["frames"]) == len(trace) + 1
    for frame, extra in zip(replay["frames"][1:], trace):
        frame.update(extra)
    last = replay["frames"][-1]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": "Windows native ChaseGameCore (independent simulation, not official GameCore)",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_load": "strict=True; all keys matched",
        "parameters": sum(p.numel() for p in agent.model.parameters()),
        "policy": "Agent deterministic evaluation action; recurrent state reset at episode start",
        "seed": args.seed, "map_id": args.map, "env_config": rules,
        "map_path": str(map_path), "map_sha256": sha256(map_path),
        "gamecore_src": str(gamecore_src),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [
            ROOT / "code/agent_ppo/agent.py", ROOT / "code/agent_ppo/conf/conf.py",
            ROOT / "code/agent_ppo/model/model.py", ROOT / "code/agent_ppo/feature/preprocessor.py",
            Path(__file__), Path(__file__).with_name("replay_viewer.html"),
        ]},
        "gamecore_source_sha256": {str(p.relative_to(gamecore_src)): sha256(p)
                                    for p in sorted((gamecore_src / "chase_gamecore").rglob("*.py"))},
        "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "elapsed_seconds": elapsed,
        "summary": {
            "steps": last["step_no"], "score": last["score"],
            "terminated": last["terminated"], "truncated": last["truncated"],
            "treasures_collected": sum(o["type"] == "treasure" and not o["active"] for o in last["organs"]),
            "flash_actions": sum(f["action"] is not None and f["action"] >= 8 for f in replay["frames"]),
            "explored_ratio": last["explored_ratio"],
            "events": last["events"],
        },
    }
    replay["metadata"]["run"] = manifest
    # Reject NaN/Inf so the exported document is valid JSON and JavaScript.
    payload = json.dumps(replay, ensure_ascii=False, separators=(",", ":"), default=json_value, allow_nan=False)
    (output / "replay.json").write_text(payload, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    template = Path(__file__).with_name("replay_viewer.html").read_text(encoding="utf-8")
    html = template.replace("/*__REPLAY_DATA__*/null", payload.replace("<", "\\u003c"))
    (output / "replay.html").write_text(html, encoding="utf-8")
    print(json.dumps({"output": str(output), **manifest["summary"], "elapsed_seconds": elapsed}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
