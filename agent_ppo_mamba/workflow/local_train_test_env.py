#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""Minimal local environment for Windows train_test smoke runs."""

from __future__ import annotations

from agent_ppo_mamba.conf.conf import Config


_MOVE_DELTAS = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)


class LocalTrainTestEnv:
    """Generate deterministic env observations without an external game server.

    This class is selected only by Windows train_test env overrides. It is not
    part of the Docker training runtime, where aisrv connects to the real
    platform environment.
    """

    def __init__(self):
        self.episode_len = 8
        self.step_no = 0
        self.hero_x = Config.MAP_SIZE // 2
        self.hero_z = Config.MAP_SIZE // 2
        self.total_score = 0.0

    def reset(self, usr_conf):
        env_conf = (usr_conf or {}).get("env_conf", {})
        self.episode_len = int(env_conf.get("train_test_episode_len", 8))
        self.step_no = 0
        self.hero_x = Config.MAP_SIZE // 2
        self.hero_z = Config.MAP_SIZE // 2
        self.total_score = 0.0
        return self._obs(terminated=False, truncated=False)

    def step(self, action_data):
        try:
            action = int(action_data)
        except (TypeError, ValueError):
            action = 0

        move_id = action % Config.MOVE_ACTION_NUM
        dx, dz = _MOVE_DELTAS[move_id]
        self.hero_x = max(0, min(Config.MAP_SIZE - 1, self.hero_x + dx))
        self.hero_z = max(0, min(Config.MAP_SIZE - 1, self.hero_z + dz))
        self.step_no += 1
        self.total_score += 1.0

        truncated = self.step_no >= self.episode_len
        return 0.0, self._obs(terminated=False, truncated=truncated)

    def _obs(self, terminated, truncated):
        local_map = [[1 for _ in range(Config.LOCAL_MAP_SIZE)] for _ in range(Config.LOCAL_MAP_SIZE)]
        return {
            "observation": {
                "step_no": self.step_no,
                "frame_state": {
                    "heroes": {
                        "pos": {"x": self.hero_x, "z": self.hero_z},
                        "flash_cooldown": 0,
                        "buff_remaining_time": 0,
                    },
                    "monsters": [],
                    "organs": [],
                },
                "env_info": {
                    "step_no": self.step_no,
                    "max_step": self.episode_len,
                    "pos": {"x": self.hero_x, "z": self.hero_z},
                    "total_score": self.total_score,
                    "treasures_collected": 0,
                    "collected_buff": 0,
                    "buff_refresh_time": Config.BUFF_COOLDOWN_DEFAULT,
                },
                "map_info": local_map,
                "legal_action": [1 for _ in range(Config.ACTION_NUM)],
            },
            "terminated": terminated,
            "truncated": truncated,
            "extra_info": {"result_code": 0, "result_message": "ok"},
        }
