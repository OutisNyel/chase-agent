#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Feature preprocessor and reward design for Gorge Chase PPO (agent_ppo_copilot_sonnet55).
峡谷追猎 PPO 特征预处理与奖励设计。
"""

import numpy as np
from agent_ppo_copilot_sonnet55.conf.conf import Config

# Map size / 地图尺寸（128×128）
MAP_SIZE = 128.0
VISION_RADIUS = 10.0
# Max monster speed / 最大怪物速度
MAX_MONSTER_SPEED = 5.0
# Max flash cooldown / 最大闪现冷却步数
MAX_FLASH_CD = 100.0
# Max buff duration / buff最大持续时间
MAX_BUFF_DURATION = 50.0

# 8 movement directions (dx, dz) matching ChaseGameCore action IDs 0..7
_DIRECTIONS_8 = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)


def _norm(v, v_max, v_min=0.0):
    """Normalize value to [0, 1]."""
    val = float(v)
    if not np.isfinite(val):
        return 0.0
    val = float(np.clip(val, v_min, v_max))
    return (val - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 1000
        self.last_min_monster_dist_norm = 0.5
        self.last_monster_in_view = False
        self.last_treasures_collected = 0
        self.last_collected_buff = 0
        self.visited_cells = set()
        self.last_seen_monster_pos = None
        self.last_seen_monster_age = 999
        self.pos_history = []
        self.last_treasure_dist_norm = None
        self.best_treasure_dist = {}

    def feature_process(self, env_obs, last_action):
        """Process env_obs into feature vector, legal_action mask, and reward."""
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation["legal_action"]

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 1000)

        # Hero self features (4D)
        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        hx = float(hero_pos["x"])
        hz = float(hero_pos["z"])
        hero_x_norm = _norm(hx, MAP_SIZE)
        hero_z_norm = _norm(hz, MAP_SIZE)
        flash_cd_norm = _norm(hero["flash_cooldown"], MAX_FLASH_CD)
        buff_remain_norm = _norm(hero["buff_remaining_time"], MAX_BUFF_DURATION)
        hero_feat = np.array([hero_x_norm, hero_z_norm, flash_cd_norm, buff_remain_norm], dtype=np.float32)

        # Track visited cells for exploration
        cell = (int(hx), int(hz))
        is_new_cell = float(cell not in self.visited_cells)
        self.visited_cells.add(cell)

        # Monster features
        monsters = frame_state.get("monsters", [])
        monster_feats = []
        min_raw_dist = float("inf")
        cur_min_dist_norm = 1.0
        any_monster_in_view = False
        nearest_seen_pos = None

        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                is_in_view = float(m.get("is_in_view", 0))
                m_pos = m["pos"]
                if is_in_view:
                    any_monster_in_view = True
                    mx = float(m_pos["x"])
                    mz = float(m_pos["z"])
                    m_x_norm = _norm(mx, MAP_SIZE)
                    m_z_norm = _norm(mz, MAP_SIZE)
                    m_speed_norm = _norm(m.get("speed", 1), MAX_MONSTER_SPEED)
                    dx_rel = float(np.clip((mx - hx) / VISION_RADIUS, -1.0, 1.0))
                    dz_rel = float(np.clip((mz - hz) / VISION_RADIUS, -1.0, 1.0))
                    raw_dist = float(np.hypot(hx - mx, hz - mz))
                    dist_norm = _norm(raw_dist, MAP_SIZE * 1.41)
                    if raw_dist < min_raw_dist:
                        min_raw_dist = raw_dist
                        nearest_seen_pos = (mx, mz)
                    cur_min_dist_norm = min(cur_min_dist_norm, dist_norm)
                else:
                    m_x_norm = 0.0
                    m_z_norm = 0.0
                    m_speed_norm = 0.0
                    dx_rel = 0.0
                    dz_rel = 0.0
                    dist_norm = 1.0

                if Config.USE_RICH_OBS:
                    monster_feats.append(
                        np.array(
                            [is_in_view, dx_rel, dz_rel, m_x_norm, m_z_norm, m_speed_norm, dist_norm],
                            dtype=np.float32,
                        )
                    )
                else:
                    monster_feats.append(
                        np.array([is_in_view, m_x_norm, m_z_norm, m_speed_norm, dist_norm], dtype=np.float32)
                    )
            else:
                dim = 7 if Config.USE_RICH_OBS else 5
                monster_feats.append(np.zeros(dim, dtype=np.float32))

        if nearest_seen_pos is not None:
            self.last_seen_monster_pos = nearest_seen_pos
            self.last_seen_monster_age = 0
        else:
            self.last_seen_monster_age = min(self.last_seen_monster_age + 1, 999)

        # Legal action mask (8D or 16D)
        act_dim = Config.ACTION_NUM
        legal_action = [1] * act_dim
        if isinstance(legal_act_raw, (list, tuple, np.ndarray)) and len(legal_act_raw) > 0:
            raw_list = list(legal_act_raw)
            if Config.USE_V7_FIXES and len(raw_list) >= act_dim and all(isinstance(v, (bool, int, np.bool_, np.integer)) and int(v) in (0, 1) for v in raw_list):
                legal_action = [int(bool(raw_list[j])) for j in range(act_dim)]
            elif isinstance(raw_list[0], bool):
                legal_action = [int(raw_list[j]) if j < len(raw_list) else 0 for j in range(act_dim)]
            else:
                valid_set = {int(a) for a in raw_list if 0 <= int(a) < act_dim}
                legal_action = [1 if j in valid_set else 0 for j in range(act_dim)]
        if sum(legal_action) == 0:
            legal_action = [1] * act_dim

        if Config.USE_RICH_OBS:
            # Nearest active treasure (sub_type == 1) & buff (sub_type == 2)
            organs = frame_state.get("organs", [])
            treasure_feat = self._nearest_organ_feat(organs, sub_type=1, hx=hx, hz=hz)
            buff_feat = self._nearest_organ_feat(organs, sub_type=2, hx=hx, hz=hz)

            # Centered 5x5 local map passability (25D) + 8-dir raycast depth (8D)
            map_feat = np.zeros(25, dtype=np.float32)
            ray_feat = np.zeros(8, dtype=np.float32)
            if map_info is not None and len(map_info) >= 5:
                h_map = len(map_info)
                w_map = len(map_info[0])
                center = h_map // 2
                flat_idx = 0
                for row in range(center - 2, center + 3):
                    for col in range(center - 2, center + 3):
                        if 0 <= row < h_map and 0 <= col < w_map:
                            map_feat[flat_idx] = float(map_info[row][col] != 0)
                        flat_idx += 1

                max_ray = int(VISION_RADIUS)
                for d_idx, (dx, dz) in enumerate(_DIRECTIONS_8):
                    free_steps = 0
                    for step_k in range(1, max_ray + 1):
                        rr = center + dz * step_k
                        cc = center + dx * step_k
                        if 0 <= rr < h_map and 0 <= cc < w_map and map_info[rr][cc] != 0:
                            free_steps += 1
                        else:
                            break
                    ray_feat[d_idx] = free_steps / float(max_ray)

            # Last-known monster memory (3D): [recency, dx_rel, dz_rel]
            if self.last_seen_monster_pos is not None and self.last_seen_monster_age <= 20:
                recency = 1.0 - (self.last_seen_monster_age / 20.0)
                lmx, lmz = self.last_seen_monster_pos
                ldx = float(np.clip((lmx - hx) / (VISION_RADIUS * 2.0), -1.0, 1.0))
                ldz = float(np.clip((lmz - hz) / (VISION_RADIUS * 2.0), -1.0, 1.0))
                mem_feat = np.array([recency, ldx, ldz], dtype=np.float32)
            else:
                mem_feat = np.zeros(3, dtype=np.float32)

            step_norm = _norm(self.step_no, self.max_step)
            treasures_norm = _norm(env_info.get("treasures_collected", 0), 10.0)
            if Config.USE_V5_FIXES and self.pos_history:
                recent_w = self.pos_history[-11:] + [cell]
                unique_ratio = len(set(recent_w)) / float(len(recent_w))
            else:
                unique_ratio = step_norm
            progress_feat = np.array([step_norm, unique_ratio, treasures_norm, is_new_cell], dtype=np.float32)

            feature = np.concatenate(
                [
                    hero_feat,
                    monster_feats[0],
                    monster_feats[1],
                    treasure_feat,
                    buff_feat,
                    map_feat,
                    ray_feat,
                    mem_feat,
                    np.array(legal_action, dtype=np.float32),
                    progress_feat,
                ]
            )
            if Config.USE_V6_FIXES:
                treasure_dir_8 = np.zeros(8, dtype=np.float32)
                nearest = None
                dist = float("inf")
                for org in organs:
                    if int(org.get("sub_type", 0)) != 1 or int(org.get("status", 0)) != 1:
                        continue
                    pos = org.get("pos", {})
                    ox, oz = float(pos.get("x", hx)), float(pos.get("z", hz))
                    d = np.hypot(ox - hx, oz - hz)
                    if d < dist:
                        nearest, dist = (ox, oz), d
                if nearest is not None:
                    ox, oz = nearest
                    for d_idx, (dx, dz) in enumerate(_DIRECTIONS_8):
                        if int(hx) + dx == int(ox) and int(hz) + dz == int(oz):
                            treasure_dir_8[d_idx] = 1.0
                        elif dist > 1e-6:
                            cos_sim = ((ox - hx) * dx + (oz - hz) * dz) / (dist * np.hypot(dx, dz))
                            treasure_dir_8[d_idx] = 0.5 * max(0.0, float(cos_sim))
                    if Config.USE_V7_FIXES:
                        # Gate direction prior on 1-step passability / legality to avoid pushing into walls
                        for d_idx in range(8):
                            if legal_action[d_idx] == 0 or (len(ray_feat) == 8 and ray_feat[d_idx] <= 0.0):
                                treasure_dir_8[d_idx] = 0.0
                feature = np.concatenate((feature, treasure_dir_8))
        else:
            # Baseline ppo_v0 40D features (or 48D if flash enabled)
            map_feat = np.zeros(16, dtype=np.float32)
            if map_info is not None and len(map_info) >= 13:
                center = len(map_info) // 2
                flat_idx = 0
                for row in range(center - 2, center + 2):
                    for col in range(center - 2, center + 2):
                        if 0 <= row < len(map_info) and 0 <= col < len(map_info[0]):
                            map_feat[flat_idx] = float(map_info[row][col] != 0)
                        flat_idx += 1
            step_norm = _norm(self.step_no, self.max_step)
            progress_feat = np.array([step_norm, step_norm], dtype=np.float32)
            feature = np.concatenate(
                [
                    hero_feat,
                    monster_feats[0],
                    monster_feats[1],
                    map_feat,
                    np.array(legal_action, dtype=np.float32),
                    progress_feat,
                ]
            )

        # Reward computation
        if Config.USE_SHAPED_REWARD:
            survive_reward = 0.01
            if any_monster_in_view and self.last_monster_in_view:
                dist_shaping = 0.2 * (cur_min_dist_norm - self.last_min_monster_dist_norm)
            else:
                dist_shaping = 0.0

            danger_penalty = 0.0
            if any_monster_in_view and min_raw_dist < VISION_RADIUS:
                danger_penalty = -0.05 * (1.0 - min_raw_dist / VISION_RADIUS)

            cur_treasures = int(env_info.get("treasures_collected", 0))
            cur_buffs = int(env_info.get("collected_buff", 0))
            treasure_unit = 4.0 if Config.USE_V6_FIXES else (3.0 if Config.USE_V5_FIXES else 2.0)
            treasure_reward = treasure_unit * max(0, cur_treasures - self.last_treasures_collected)
            buff_reward = 0.5 * max(0, cur_buffs - self.last_collected_buff)
            explore_reward = 0.02 * is_new_cell

            anti_stall_reward = 0.0
            treasure_approach = 0.0
            if Config.USE_V4_FIXES:
                if self.pos_history:
                    prev_x, prev_z = self.pos_history[-1]
                    if int(hx) == prev_x and int(hz) == prev_z:
                        anti_stall_reward -= 0.03
                if len(self.pos_history) >= 2:
                    p2x, p2z = self.pos_history[-2]
                    if int(hx) == p2x and int(hz) == p2z:
                        anti_stall_reward -= 0.02
                self.pos_history.append((int(hx), int(hz)))
                max_hist = 12 if Config.USE_V5_FIXES else 8
                if len(self.pos_history) > max_hist:
                    self.pos_history.pop(0)

                safe_phase = (not any_monster_in_view) or (min_raw_dist >= 6.0)
                if Config.USE_V5_FIXES:
                    if len(self.pos_history) >= 10 and safe_phase:
                        u_ratio = len(set(self.pos_history)) / float(len(self.pos_history))
                        if u_ratio < 0.75:
                            anti_stall_reward -= 0.04 * (0.75 - u_ratio) / 0.75
                        net_disp = float(np.hypot(hx - self.pos_history[0][0], hz - self.pos_history[0][1]))
                        if net_disp <= 2.5:
                            anti_stall_reward -= 0.02

                    # Strictly monotonic per-treasure approach reward (prevents hovering/farming)
                    if Config.USE_RICH_OBS:
                        for org in organs:
                            if int(org.get("sub_type", 0)) != 1 or int(org.get("status", 0)) != 1:
                                continue
                            pos = org.get("pos", {})
                            ox = float(pos.get("x", hx))
                            oz = float(pos.get("z", hz))
                            key = org.get("config_id", (int(ox), int(oz)))
                            d = float(np.hypot(ox - hx, oz - hz))
                            prev_best = self.best_treasure_dist.get(key)
                            if prev_best is None:
                                self.best_treasure_dist[key] = d
                            elif d < prev_best:
                                approach_coef = 0.20 if Config.USE_V6_FIXES else 0.03
                                treasure_approach += approach_coef * (prev_best - d) / VISION_RADIUS
                                self.best_treasure_dist[key] = d
                        if Config.USE_V7_FIXES:
                            treasure_approach = min(treasure_approach, 0.04)
                else:
                    if len(self.pos_history) >= 6 and safe_phase:
                        net_disp = float(np.hypot(hx - self.pos_history[0][0], hz - self.pos_history[0][1]))
                        if net_disp <= 1.5:
                            anti_stall_reward -= 0.02

                    if Config.USE_RICH_OBS and treasure_feat[0] > 0.5:
                        cur_t_dist = float(treasure_feat[3])
                        if self.last_treasure_dist_norm is not None:
                            treasure_approach = 0.05 * (self.last_treasure_dist_norm - cur_t_dist)
                        self.last_treasure_dist_norm = cur_t_dist
                    else:
                        self.last_treasure_dist_norm = None

            if Config.USE_V7_FIXES:
                self.last_treasures_collected = max(self.last_treasures_collected, cur_treasures)
                self.last_collected_buff = max(self.last_collected_buff, cur_buffs)
            else:
                self.last_treasures_collected = cur_treasures
                self.last_collected_buff = cur_buffs
            self.last_monster_in_view = any_monster_in_view
            self.last_min_monster_dist_norm = cur_min_dist_norm

            reward = [
                survive_reward
                + dist_shaping
                + danger_penalty
                + treasure_reward
                + buff_reward
                + explore_reward
                + anti_stall_reward
                + treasure_approach
            ]
        else:
            survive_reward = 0.01
            dist_shaping = 0.1 * (cur_min_dist_norm - self.last_min_monster_dist_norm)
            self.last_min_monster_dist_norm = cur_min_dist_norm
            reward = [survive_reward + dist_shaping]

        return feature, legal_action, reward

    @staticmethod
    def _nearest_organ_feat(organs, sub_type: int, hx: float, hz: float) -> np.ndarray:
        best_dist = float("inf")
        best_dx = 0.0
        best_dz = 0.0
        found = 0.0
        for org in organs:
            if int(org.get("sub_type", 0)) != sub_type or int(org.get("status", 0)) != 1:
                continue
            pos = org.get("pos", {})
            ox = float(pos.get("x", hx))
            oz = float(pos.get("z", hz))
            d = float(np.hypot(ox - hx, oz - hz))
            if d < best_dist:
                best_dist = d
                best_dx = float(np.clip((ox - hx) / VISION_RADIUS, -1.0, 1.0))
                best_dz = float(np.clip((oz - hz) / VISION_RADIUS, -1.0, 1.0))
                found = 1.0
        dist_norm = _norm(best_dist, VISION_RADIUS * 1.41) if found > 0 else 1.0
        return np.array([found, best_dx, best_dz, dist_norm], dtype=np.float32)
