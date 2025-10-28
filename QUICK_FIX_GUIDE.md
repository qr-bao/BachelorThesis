# 快速修复指南 - Ray RLlib 2.50.0 新API

## 🎯 核心问题

```
AttributeError: 'MultiAgentEpisode' object has no attribute 'get_return_for_agent'
```

## ⚡ 快速修复

### 单个修改点

**原代码 (第162行):**
```python
agent_rewards = episode.get_return_for_agent(agent_id)
```

**修复后:**
```python
agent_rewards = episode.agent_episodes[agent_id].get_return()
```

### 完整回调函数修复

**原代码:**
```python
def on_episode_end(self, *, episode, **kwargs):
    for agent_id in episode.agent_ids:
        agent_rewards = episode.get_return_for_agent(agent_id)  # ❌ 错误
        # ... 处理奖励
```

**修复后:**
```python
def on_episode_end(self, *, episode, **kwargs):
    for agent_id, single_agent_episode in episode.agent_episodes.items():
        agent_rewards = single_agent_episode.get_return()  # ✅ 正确
        # ... 处理奖励
```

## 📋 常见操作对照表

| 操作 | 旧API ❌ | 新API ✅ |
|------|----------|----------|
| **获取agent奖励** | `episode.get_return_for_agent(id)` | `episode.agent_episodes[id].get_return()` |
| **遍历所有agents** | `for id in episode.agent_ids:` | `for id, ep in episode.agent_episodes.items():` |
| **获取奖励列表** | `episode.get_rewards()` | `ep.rewards` (对每个agent) |
| **获取观察** | `episode.observations[id]` | `episode.agent_episodes[id].observations` |
| **获取动作** | `episode.actions[id]` | `episode.agent_episodes[id].actions` |
| **episode长度** | `len(episode)` | `len(episode.agent_episodes[id])` (每个agent) |

## 🔧 完整修复模板

复制以下代码到您的回调函数：

```python
from ray.rllib.callbacks.callbacks import RLlibCallback
import numpy as np

class AgentLifecycleMonitor(RLlibCallback):
    def __init__(self):
        super().__init__()
        self.episode_count = 0

    def on_episode_end(self, *, episode, **kwargs):
        self.episode_count += 1

        # ✅ 使用新API
        predator_rewards = []
        prey_rewards = []

        # 遍历所有agent的episode数据
        for agent_id, single_agent_ep in episode.agent_episodes.items():
            # 获取该agent的总奖励
            total_reward = single_agent_ep.get_return()

            # 分类统计
            if "predator" in agent_id:
                predator_rewards.append(total_reward)
            elif "prey" in agent_id:
                prey_rewards.append(total_reward)

        # 计算平均值
        avg_pred = np.mean(predator_rewards) if predator_rewards else 0.0
        avg_prey = np.mean(prey_rewards) if prey_rewards else 0.0

        # 打印信息
        print(f"\nEpisode {self.episode_count}:")
        print(f"  Predators: {len(predator_rewards)}, Avg Reward: {avg_pred:.2f}")
        print(f"  Prey: {len(prey_rewards)}, Avg Reward: {avg_prey:.2f}")

        # 记录自定义指标
        episode.custom_metrics['avg_predator_reward'] = avg_pred
        episode.custom_metrics['avg_prey_reward'] = avg_prey
```

## 📝 修复步骤

1. **找到错误文件**
   ```bash
   # 您的训练文件（例如 train_minimal.py）
   ```

2. **定位错误行**
   - 搜索 `get_return_for_agent`
   - 通常在 `on_episode_end` 回调中

3. **应用修复**
   - 方法1: 使用上面的完整模板替换整个回调类
   - 方法2: 仅修改错误行（见"单个修改点"）

4. **测试运行**
   ```bash
   python train_minimal.py  # 或您的训练脚本
   ```

## ✅ 验证修复

运行后应该看到：
```
Episode 1:
  Predators: 5, Avg Reward: 123.45
  Prey: 8, Avg Reward: 67.89

Episode 2:
  Predators: 6, Avg Reward: 134.56
  Prey: 9, Avg Reward: 78.90
...
```

而不是：
```
❌ AttributeError: 'MultiAgentEpisode' object has no attribute 'get_return_for_agent'
```

## 🎁 完整文件

我已经为您创建了完整的修复版本：
- **`train_minimal_fixed.py`** - 完整的修复版训练脚本
- 直接运行即可使用

## 💡 关键要点

1. ✅ **您的环境代码是正确的** - 所有测试通过
2. ❌ **问题在于回调函数** - 使用了旧API
3. 🔧 **只需修改回调** - 环境代码不需要改动
4. 📦 **新API结构**: `MultiAgentEpisode` → `agent_episodes` → `SingleAgentEpisode`

## 🚀 立即开始

```bash
# 使用修复版脚本
python train_minimal_fixed.py

# 或修复您现有的脚本
# 1. 打开 train_minimal.py
# 2. 找到 on_episode_end 函数
# 3. 替换 episode.get_return_for_agent(id)
#    为 episode.agent_episodes[id].get_return()
```

## ❓ 需要帮助？

如果遇到其他问题：
1. 检查 `API_CHANGES_EXPLANATION.md` 获取详细说明
2. 查看 `train_minimal_fixed.py` 获取完整示例
3. 确保使用 Ray RLlib 2.50.0 或更高版本
