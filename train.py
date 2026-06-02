#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from kaiwudrl.common.utils.train_test_utils import run_train_test

# To run training, modify algorithm_name to one value in algorithm_name_list.
algorithm_name_list = ["ppo"]
algorithm_name = "ppo"


def _app_conf_path(name):
    return f"code/conf/app_conf_gorge_chase_{name}.toml"


if __name__ == "__main__":
    run_train_test(
        algorithm_name=algorithm_name,
        algorithm_name_list=algorithm_name_list,
        env_vars={
            "is_train_test": "False",
            "replay_buffer_capacity": "128",
            "preload_ratio": "0.125",
            "train_batch_size": "8",
            "dump_model_freq": "1",
            "preload_model": "True",
            "preload_model_dir": "code/agent_ppo/ckpt",
            "preload_model_id": "0",
            "app_conf": _app_conf_path(algorithm_name),
            "noselfplay_app_conf": _app_conf_path(algorithm_name),
            "selfplay_app_conf": _app_conf_path(algorithm_name),
        },
        check_model_method="listdir_count",
        check_train_success_flag=False,
    )
