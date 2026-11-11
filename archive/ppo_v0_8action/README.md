# ppo_v0_8action

最原始的无闪现 PPO：8 个移动动作，40 维特征，纯 MLP（64→32），单价值头。

- 来源：官方镜像 `kaiwu-pub.tencentcloudcr.com/project/gorge_chase/edu/win_gpu:15.0.1` 的 `/data/projects/gorge_chase/agent_ppo`。
- 等同于 GorgeChase 历史提交 `bf26d18` 的 `code/agent_ppo`。
- 保持包名 `agent_ppo` 不变；使用时把 `agent_ppo` 复制或重命名到 `code/` 下，不要和现有 `agent_ppo` 同时存在。
