#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from pathlib import Path

from kaiwudrl.common.utils.train_test_utils import run_train_test


# To switch training behavior, select a profile below instead of editing helper
# functions. Every profile must spell out its preload policy explicitly.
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
    },
    "ppo_backup": {
        "algorithm_name": "ppo_backup",
        "app_conf": "code/conf/app_conf_gorge_chase_ppo_backup.toml",
        "preload": {
            "enabled": False,
        },
    },
}

BASE_TRAIN_ENV = {
    "is_train_test": "False",
    "replay_buffer_capacity": "128",
    "preload_ratio": "0.125",
    "train_batch_size": "8",
    "dump_model_freq": "1",
}

AUTO_PRELOAD_IDS = {"", "0", "auto", "unique"}


def _selected_profile():
    try:
        return TRAIN_PROFILES[train_profile_name]
    except KeyError as exc:
        names = ", ".join(sorted(TRAIN_PROFILES))
        raise ValueError(
            f"unknown train_profile_name={train_profile_name!r}; choose one of: {names}"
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


if __name__ == "__main__":
    profile = _selected_profile()
    algorithm_name = profile["algorithm_name"]
    run_train_test(
        algorithm_name=algorithm_name,
        algorithm_name_list=_algorithm_name_list(),
        env_vars=_build_env_vars(profile),
        check_model_method="listdir_count",
        check_train_success_flag=False,
    )
