#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Configuration for Gorge Chase PPO (agent_ppo_copilot_sonnet55).
峡谷追猎 PPO 配置。
"""

import os


def _env_flag(name: str, default: bool = True) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "")


class Config:
    # Ablation switches (default: all enabled)
    USE_RICH_OBS = _env_flag("AGY_USE_RICH_OBS", True)
    USE_SHAPED_REWARD = _env_flag("AGY_USE_SHAPED_REWARD", True)
    USE_PPO_STABILITY = _env_flag("AGY_USE_PPO_STABILITY", True)
    USE_FLASH = _env_flag("AGY_USE_FLASH", True)
    USE_V4_FIXES = _env_flag("AGY_USE_V4", True)
    USE_V5_FIXES = _env_flag("AGY_USE_V5", True)
    USE_V6_FIXES = _env_flag("AGY_USE_V6", True)
    USE_V7_FIXES = _env_flag("AGY_USE_V7", True)

    # Action space / 动作空间：16 (8 move + 8 flash) or 8 (move only)
    ACTION_NUM = 16 if USE_FLASH else 8

    # Feature dimensions / 特征维度
    if USE_RICH_OBS:
        # 4 (hero) + 14 (2 monsters x 7) + 8 (2 organs x 4) + 25 (5x5 map)
        # + 8 (8-dir raycast) + 3 (last-known monster) + ACTION_NUM (legal) + 4 (progress)
        FEATURES = [4, 7, 7, 4, 4, 25, 8, 3, ACTION_NUM, 4]
        if USE_V6_FIXES:
            FEATURES.append(8)
    else:
        # Baseline ppo_v0: 40D (or 48D if flash enabled)
        FEATURES = [4, 5, 5, 16, ACTION_NUM, 2]

    FEATURE_SPLIT_SHAPE = FEATURES
    FEATURE_LEN = sum(FEATURE_SPLIT_SHAPE)
    DIM_OF_OBSERVATION = FEATURE_LEN

    # Value head / 价值头：单头生存奖励
    VALUE_NUM = 1

    # PPO hyperparameters / PPO 超参数
    WIDE = _env_flag("CS55_WIDE")
    ENTROPY_ANNEAL = _env_flag("CS55_ENTROPY_ANNEAL")
    GAMMA = float(os.environ.get("CS55_GAMMA", "0.995"))
    LAMDA = 0.95
    INIT_LEARNING_RATE_START = 0.0005 if USE_PPO_STABILITY else 0.0003
    CLIP_PARAM = 0.2
    GRAD_CLIP_RANGE = 0.5

    if USE_PPO_STABILITY:
        BETA_START = 0.003
        VF_COEF = 0.5
        ACCUM_BATCHES = 1
        NORMALIZE_ADV = True
        USE_LAYER_NORM = True
    else:
        BETA_START = 0.001
        VF_COEF = 1.0
        ACCUM_BATCHES = 1
        NORMALIZE_ADV = False
        USE_LAYER_NORM = False

    if ENTROPY_ANNEAL:
        BETA_START = 0.006
    BETA_END = 0.001
    BETA_ANNEAL_STEPS = 100000
