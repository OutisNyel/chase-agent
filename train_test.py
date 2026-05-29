#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from kaiwudrl.common.utils.train_test_utils import run_train_test

# To run the train_test, modify algorithm_name to one value in algorithm_name_list.
algorithm_name_list = ["ppo", "ppo_backup"]
algorithm_name = "ppo_backup"


if __name__ == "__main__":
    run_train_test(
        algorithm_name=algorithm_name,
        algorithm_name_list=algorithm_name_list,
        env_vars={
            "replay_buffer_capacity": "10",
            "preload_ratio": "0.2",
            "train_batch_size": "2",
            "dump_model_freq": "1",
            "preload_model": "False",
            "app_conf": f"code/conf/app_conf_gorge_chase_{algorithm_name}.toml",
            "noselfplay_app_conf": f"code/conf/app_conf_gorge_chase_{algorithm_name}.toml",
            "selfplay_app_conf": f"code/conf/app_conf_gorge_chase_{algorithm_name}.toml",
        },
    )
