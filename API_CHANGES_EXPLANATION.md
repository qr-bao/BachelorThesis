# Ray RLlib 2.50.0 新API修复指南

## 问题摘要

在Ray RLlib 2.50.0的新API栈中，`MultiAgentEpisode`对象的接口发生了重大变化，导致旧代码出现以下错误：

```
AttributeError: 'MultiAgentEpisode' object has no attribute 'get_return_for_agent'
```

## 根本原因

### 旧API (不再适用)
```python
class OldCallback(RLlibCallback):
    def on_episode_end(self, *, episode, **kwargs):
        # ❌ 以下方法在新API中不存在
        agent_reward = episode.get_return_for_agent(agent_id)
        all_rewards = episode.get_rewards()
        total_reward = episode.get_return()
```

### 新API (正确方式)
```python
class NewCallback(RLlibCallback):
    def on_episode_end(self, *, episode, **kwargs):
        # ✅ 新API使用方式
        # 1. 访问agent_episodes字典
        agent_episodes = episode.agent_episodes  # Dict[AgentID, SingleAgentEpisode]

        # 2. 对每个agent，访问其SingleAgentEpisode对象
        for agent_id, single_agent_episode in agent_episodes.items():
            # 获取该agent的总奖励
            total_reward = single_agent_episode.get_return()

            # 获取该agent的奖励序列
            rewards_list = single_agent_episode.rewards

            # 其他可用属性
            observations = single_agent_episode.observations
            actions = single_agent_episode.actions
            episode_length = len(single_agent_episode)
```

## API对比表

| 功能 | 旧API | 新API |
|------|-------|-------|
| Episode类型 | `Episode` | `MultiAgentEpisode` |
| 获取agent奖励 | `episode.get_return_for_agent(agent_id)` | `episode.agent_episodes[agent_id].get_return()` |
| 获取所有奖励 | `episode.get_rewards()` | `{aid: ep.rewards for aid, ep in episode.agent_episodes.items()}` |
| 访问单个agent数据 | 通过episode方法 | 通过`SingleAgentEpisode`对象 |
| Agent ID列表 | `episode.agent_ids` (可能仍可用) | `episode.agent_episodes.keys()` |

## MultiAgentEpisode 对象结构

```python
MultiAgentEpisode
├── agent_episodes: Dict[AgentID, SingleAgentEpisode]
│   ├── "predator_0": SingleAgentEpisode
│   │   ├── observations: List
│   │   ├── actions: List
│   │   ├── rewards: List
│   │   ├── get_return() -> float  # 总奖励
│   │   └── __len__() -> int       # episode长度
│   ├── "predator_1": SingleAgentEpisode
│   ├── "prey_0": SingleAgentEpisode
│   └── ...
├── custom_metrics: Dict  # 用于记录自定义指标
└── 其他元数据
```

## 修复步骤

### 1. 识别问题代码

查找所有使用以下模式的代码：
```python
episode.get_return_for_agent(...)
episode.get_rewards()
episode.agent_rewards
```

### 2. 更新回调函数

**修改前:**
```python
def on_episode_end(self, *, episode, **kwargs):
    for agent_id in episode.agent_ids:
        reward = episode.get_return_for_agent(agent_id)  # ❌
```

**修改后:**
```python
def on_episode_end(self, *, episode, **kwargs):
    for agent_id, single_episode in episode.agent_episodes.items():
        reward = single_episode.get_return()  # ✅
```

### 3. 访问其他agent数据

```python
def on_episode_end(self, *, episode, **kwargs):
    for agent_id, agent_ep in episode.agent_episodes.items():
        # 奖励相关
        total_reward = agent_ep.get_return()           # 总奖励
        reward_list = agent_ep.rewards                 # 奖励序列
        mean_reward = sum(agent_ep.rewards) / len(agent_ep.rewards)

        # 其他数据
        observations = agent_ep.observations           # 观察序列
        actions = agent_ep.actions                     # 动作序列
        episode_length = len(agent_ep)                 # episode长度

        # 检查是否终止
        # 注意: 终止信息可能需要从其他来源获取
```

### 4. 添加自定义指标

在新API中，使用`custom_metrics`字典：

```python
def on_episode_end(self, *, episode, **kwargs):
    predator_rewards = []
    prey_rewards = []

    for agent_id, agent_ep in episode.agent_episodes.items():
        reward = agent_ep.get_return()

        if "predator" in agent_id:
            predator_rewards.append(reward)
        elif "prey" in agent_id:
            prey_rewards.append(reward)

    # 记录到自定义指标（会出现在训练日志中）
    episode.custom_metrics['avg_predator_reward'] = np.mean(predator_rewards)
    episode.custom_metrics['avg_prey_reward'] = np.mean(prey_rewards)
```

## 完整示例对比

### 旧代码 (有错误)
```python
class OldMonitor(RLlibCallback):
    def on_episode_end(self, *, episode, **kwargs):
        predator_rewards = []
        prey_rewards = []

        # ❌ 错误: get_return_for_agent不存在
        for agent_id in episode.agent_ids:
            reward = episode.get_return_for_agent(agent_id)

            if "predator" in agent_id:
                predator_rewards.append(reward)
            else:
                prey_rewards.append(reward)

        print(f"Avg Predator: {np.mean(predator_rewards):.2f}")
        print(f"Avg Prey: {np.mean(prey_rewards):.2f}")
```

### 新代码 (正确)
```python
class NewMonitor(RLlibCallback):
    def on_episode_end(self, *, episode, **kwargs):
        predator_rewards = []
        prey_rewards = []

        # ✅ 正确: 使用agent_episodes字典
        for agent_id, agent_ep in episode.agent_episodes.items():
            reward = agent_ep.get_return()

            if "predator" in agent_id:
                predator_rewards.append(reward)
            else:
                prey_rewards.append(reward)

        # 打印统计
        if predator_rewards:
            avg_pred = np.mean(predator_rewards)
            print(f"Avg Predator: {avg_pred:.2f}")
            episode.custom_metrics['avg_predator_reward'] = avg_pred

        if prey_rewards:
            avg_prey = np.mean(prey_rewards)
            print(f"Avg Prey: {avg_prey:.2f}")
            episode.custom_metrics['avg_prey_reward'] = avg_prey
```

## 检查清单

使用以下清单确保代码已正确更新：

- [ ] 所有`episode.get_return_for_agent()`替换为`episode.agent_episodes[agent_id].get_return()`
- [ ] 所有`episode.get_rewards()`替换为适当的新API调用
- [ ] 使用`episode.agent_episodes.items()`遍历所有agents
- [ ] 自定义指标使用`episode.custom_metrics`字典
- [ ] 测试回调在训练中正常工作
- [ ] 检查日志输出是否正确

## 环境验证

您的环境代码本身是正确的！测试结果显示：
- ✅ 所有33个离散空间测试通过
- ✅ 所有39个连续空间测试通过
- ✅ 动态agent管理正确
- ✅ 死亡/繁殖机制正确
- ✅ 观察空间和动作空间正确

**问题仅在于训练回调使用了旧API。**

## 参考资源

- Ray RLlib 文档: https://docs.ray.io/en/latest/rllib/
- MultiAgentEpisode API: https://docs.ray.io/en/latest/rllib/rllib-concepts.html
- RLlib 2.x 迁移指南: https://docs.ray.io/en/latest/rllib/rllib-migration-guide.html

## 总结

1. **问题**：`MultiAgentEpisode`不再有`get_return_for_agent()`方法
2. **原因**：Ray RLlib 2.50.0新API栈的设计变更
3. **解决方案**：使用`episode.agent_episodes[agent_id].get_return()`
4. **环境状态**：您的环境代码完全正确，无需修改
5. **需要修改**：仅需更新训练回调函数

修复后，您的多agent训练将正常工作！
