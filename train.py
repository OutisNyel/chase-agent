#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import os
from pathlib import Path

from kaiwudrl.common.utils.train_test_utils import run_train_test as run_local_training_session


# To switch training behavior, set ROOT_CHASE_TRAIN_PROFILE or edit this
# default. Every profile must spell out its preload policy explicitly.
train_profile_name = "ppo_backup"

TRAIN_PROFILES = {
    "ppo": {
        "algorithm_name": "ppo",
        "app_conf": "code/conf/app_conf_gorge_chase_ppo.toml",
        "preload": {
            "enabled": True,
            "model_dir": "code/agent_ppo/ckpt",
            "model_id": "3713",
        },
        "stop_on_checkpoint": False,
    },
    "ppo_backup": {
        "algorithm_name": "ppo_backup",
        "app_conf": "code/conf/app_conf_gorge_chase_ppo_backup.toml",
        "preload": {
            "enabled": False,
        },
        "stop_on_checkpoint": False,
    },
}

BASE_TRAIN_ENV = {
    "is_train_test": "True",
    "replay_buffer_capacity": "128",
    "preload_ratio": "0.125",
    "train_batch_size": "8",
    "dump_model_freq": "1",
    "max_save_model_file_count": "100000",
}

AUTO_PRELOAD_IDS = {"", "0", "auto", "unique"}


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    raise ValueError(f"{name} must be a boolean value, got {value!r}")


def _selected_profile(profile_name=None):
    selected_name = profile_name or os.environ.get(
        "ROOT_CHASE_TRAIN_PROFILE",
        train_profile_name,
    )
    try:
        return TRAIN_PROFILES[selected_name]
    except KeyError as exc:
        names = ", ".join(sorted(TRAIN_PROFILES))
        raise ValueError(
            f"unknown train profile={selected_name!r}; choose one of: {names}"
        ) from exc


def _algorithm_name_list():
    return sorted({profile["algorithm_name"] for profile in TRAIN_PROFILES.values()})


def _validate_preload(model_dir, model_id):
    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"preload model_dir not found: {model_dir}")

    normalized_id = str(model_id).strip().lower()
    if normalized_id in AUTO_PRELOAD_IDS:
        matches = sorted(path.glob("model.ckpt-*.pkl"))
        if len(matches) != 1:
            names = [match.name for match in matches]
            raise RuntimeError(
                f"auto preload requires exactly one model.ckpt-*.pkl in {model_dir}; "
                f"found {len(matches)}: {names}"
            )
        return

    expected = path / f"model.ckpt-{model_id}.pkl"
    if not expected.is_file():
        raise FileNotFoundError(f"preload checkpoint not found: {expected}")


def _preload_env(profile):
    preload = profile.get("preload", {})
    if not preload.get("enabled", False):
        return {"preload_model": "False"}

    model_dir = preload["model_dir"]
    model_id = str(preload["model_id"])
    _validate_preload(model_dir, model_id)
    return {
        "preload_model": "True",
        "preload_model_dir": model_dir,
        "preload_model_id": model_id,
    }


def _build_env_vars(profile):
    app_conf = profile["app_conf"]
    return {
        **BASE_TRAIN_ENV,
        **_preload_env(profile),
        "app_conf": app_conf,
        "noselfplay_app_conf": app_conf,
        "selfplay_app_conf": app_conf,
    }


def _stop_on_checkpoint(profile, override=None):
    if override is not None:
        return bool(override)
    return _env_bool(
        "ROOT_CHASE_STOP_ON_CHECKPOINT",
        profile.get("stop_on_checkpoint", False),
    )


def train(profile_name=None, stop_on_checkpoint=None):
    profile = _selected_profile(profile_name)
    algorithm_name = profile["algorithm_name"]
    run_local_training_session(
        algorithm_name=algorithm_name,
        algorithm_name_list=_algorithm_name_list(),
        env_vars=_build_env_vars(profile),
        check_model_method="listdir_count",
        check_train_success_flag=_stop_on_checkpoint(profile, stop_on_checkpoint),
    )


if __name__ == "__main__":
    train()
