#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Neural network model for Gorge Chase PPO (agent_ppo_copilot_sonnet55).
峡谷追猎 PPO 神经网络模型。
"""

import torch
import torch.nn as nn

from agent_ppo_copilot_sonnet55.conf.conf import Config


def make_fc_layer(in_features, out_features, std=1.0):
    """Create a linear layer with orthogonal initialization."""
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data, gain=std)
    nn.init.zeros_(fc.bias.data)
    return fc


class Model(nn.Module):
    """MLP backbone + Actor/Critic dual heads."""

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "gorge_chase_agy"
        self.device = device

        input_dim = Config.DIM_OF_OBSERVATION
        action_num = Config.ACTION_NUM
        value_num = Config.VALUE_NUM

        if Config.WIDE:
            mid_dim = 256
            self.backbone = nn.Sequential(
                make_fc_layer(input_dim, mid_dim, std=2**0.5),
                nn.LayerNorm(mid_dim),
                nn.ReLU(),
                make_fc_layer(mid_dim, mid_dim, std=2**0.5),
                nn.LayerNorm(mid_dim),
                nn.ReLU(),
            )
        elif Config.USE_LAYER_NORM:
            hidden_dim, mid_dim = 256, 128
            self.backbone = nn.Sequential(
                make_fc_layer(input_dim, hidden_dim, std=2**0.5),
                nn.LayerNorm(hidden_dim),
                nn.Tanh(),
                make_fc_layer(hidden_dim, mid_dim, std=2**0.5),
                nn.LayerNorm(mid_dim),
                nn.Tanh(),
            )
        else:
            hidden_dim, mid_dim = 128, 64
            self.backbone = nn.Sequential(
                make_fc_layer(input_dim, hidden_dim),
                nn.ReLU(),
                make_fc_layer(hidden_dim, mid_dim),
                nn.ReLU(),
            )

        def make_head(output_dim, gain):
            if not Config.WIDE:
                return make_fc_layer(mid_dim, output_dim, std=gain)
            return nn.Sequential(
                make_fc_layer(mid_dim, 64, std=2**0.5),
                nn.ReLU(),
                make_fc_layer(64, output_dim, std=gain),
            )

        self.actor_head = make_head(action_num, 0.01)
        self.critic_head = make_head(value_num, 1.0)
        if Config.USE_RICH_OBS and Config.USE_V6_FIXES:
            self.treasure_prior_scale = nn.Parameter(torch.tensor(1.5))

    def forward(self, obs, inference=False):
        hidden = self.backbone(obs)
        logits = self.actor_head(hidden)
        if Config.USE_RICH_OBS and Config.USE_V6_FIXES:
            prior = self.treasure_prior_scale * obs[:, -8:]
            if logits.shape[1] > 8:
                logits = torch.cat([logits[:, :8] + prior, logits[:, 8:]], dim=1)
            else:
                logits = logits + prior
        value = self.critic_head(hidden)
        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
