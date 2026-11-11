"""Long-running Windows-native training launcher (no Docker).

Runs learner and aisrv as local processes, with ChaseGameCore as the
environment. Use scripts/start_native_train.ps1 as the normal entry point.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from multiprocessing import Process
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
for path in (REPO_ROOT, REPO_ROOT / "code"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

ALGORITHMS = ["ppo", "ppo_backup"]
RUNTIME_SUBDIRS = {
    "log_dir": "log",
    "restore_dir": "ckpt",
    "ckpt_dir": "ckpt",
    "summary_dir": "summary",
    "user_ckpt_dir": "user_ckpt_dir",
    "model_pools_dir": "model_pool",
    "pb_model_dir": "pb_model",
    "cos_local_target_dir": "cos_local_target_dir",
    "standard_upload_file_dir": "standard_upload",
    "standard_monitor_upload_file_dir": "monitor_upload",
    "bypass_dir": "bypass",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="ppo_backup")
    parser.add_argument("--runtime-dir", default="dev/log/native_train_runtime")
    parser.add_argument("--preload", action="store_true", help="Load initial weights from preload_model_dir.")
    parser.add_argument("--clean", action="store_true", help="Delete the runtime directory before starting.")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--env-count", type=int, default=1, help="Concurrent environments per aisrv.")
    parser.add_argument("--until-checkpoints", type=int, default=0, help="Exit once this many checkpoints exist (0 = run until stopped).")
    return parser.parse_args()


def build_env(args, runtime_dir: Path) -> dict:
    from kaiwudrl.common.utils.train_test_utils import BASE_ENV_VARS, _project_train_test_env

    env = dict(BASE_ENV_VARS)
    env.update(_project_train_test_env(args.algorithm))
    # Replay/batch sizes come from code/conf/configure_app.toml, not the smoke-test overrides.
    for key in ("replay_buffer_capacity", "train_batch_size", "dump_model_freq"):
        env.pop(key)
    env.update(
        {
            "app_conf": f"code/conf/app_conf_gorge_chase_{args.algorithm}.toml",
            "noselfplay_app_conf": f"code/conf/app_conf_gorge_chase_{args.algorithm}.toml",
            "selfplay_app_conf": f"code/conf/app_conf_gorge_chase_{args.algorithm}.toml",
            "use_prometheus": "False",
            "aisrv_framework": "direct",
            "env_business_module_name": "chase_native_env",
            "env_business_class_name": "ChaseNativeEnv",
            "preload_model": "True" if args.preload else "False",
            "aisrv_connect_to_kaiwu_env_count": str(args.env_count),
        }
    )
    for key, sub in RUNTIME_SUBDIRS.items():
        path = runtime_dir / sub
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def main():
    args = parse_args()
    runtime_dir = (REPO_ROOT / args.runtime_dir).resolve()
    if REPO_ROOT not in runtime_dir.parents:
        raise SystemExit(f"runtime dir must stay under {REPO_ROOT}")
    if args.clean and runtime_dir.exists():
        import shutil

        shutil.rmtree(runtime_dir)

    os.environ.update(build_env(args, runtime_dir))
    # Windows compat switch used by the local framework adaptations.
    os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "code")])

    from kaiwudrl.common.utils.common_func import python_exec_shell
    from kaiwudrl.common.utils.train_test_utils import _project_tool_command

    code, output = python_exec_shell(_project_tool_command("change_sample_server", "zmq"))
    if code != 0:
        raise SystemExit(f"change_sample_server failed: {output}")

    from common_python.config.config_control import CONFIG
    import kaiwudrl.server.aisrv.aisrv as aisrv
    import kaiwudrl.server.learner.learner as learner

    CONFIG.set_configure_file("kaiwudrl/conf/kaiwudrl/learner.toml")
    CONFIG.parse_learner_configure()

    stop_file = runtime_dir / "STOP"
    stop_file.unlink(missing_ok=True)
    procs = [Process(target=learner.main, name="learner"), Process(target=aisrv.main, name="aisrv")]
    for proc in procs:
        proc.start()
        time.sleep(10)
        if not proc.is_alive():
            _shutdown(procs)
            raise SystemExit(f"{proc.name} exited during startup (code {proc.exitcode}); see {runtime_dir / 'log'}")

    model_glob = os.path.join(CONFIG.restore_dir, f"{CONFIG.app}_{CONFIG.algo}", "model.ckpt-*.pkl")
    print(f"Native training running. Runtime: {runtime_dir}")
    print(f"Stop: Ctrl+C, or create {stop_file}")
    last_report = 0.0
    try:
        while not stop_file.exists():
            for proc in procs:
                if not proc.is_alive():
                    raise SystemExit(f"{proc.name} exited unexpectedly (code {proc.exitcode}); see {runtime_dir / 'log'}")
            if args.until_checkpoints or time.time() - last_report >= 300:
                models = glob.glob(model_glob)
                if args.until_checkpoints and len(models) >= args.until_checkpoints:
                    print(f"Reached {len(models)} checkpoint(s); stopping.", flush=True)
                    break
                if time.time() - last_report >= 300:
                    print(f"[{time.strftime('%H:%M:%S')}] checkpoints: {len(models)}", flush=True)
                    last_report = time.time()
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown(procs)


def _shutdown(procs):
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    for proc in procs:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()


if __name__ == "__main__":
    main()
