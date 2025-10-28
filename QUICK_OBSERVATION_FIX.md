# 快速修复指南 - Observation Shape 问题

## 🎯 错误信息

```
ValueError: all input arrays must have the same shape
```

## ⚡ 根本原因

同一个policy的不同agents返回了**不同shape**的observations，导致RLlib无法批处理。

## 🔍 快速诊断

### 步骤1: 运行诊断脚本

```bash
cd <你的环境代码目录>
python diagnose_observation_shapes.py
```

查找输出中的 "❌" 标记，特别注意：
- 标记为 `(TERMINATED)` 的 - 死亡agents
- 标记为 `[SPAWNED]` 的 - 新生agents

### 步骤2: 定位问题代码

在环境代码中搜索以下关键位置：

```bash
# 1. 死亡处理
grep -n "terminations\[.*\] = True" predpreygrass_rllib_env.py

# 2. agent生成
grep -n "self.agents.append" predpreygrass_rllib_env.py

# 3. observation生成
grep -n "def _get_observation" predpreygrass_rllib_env.py
```

## 🔧 必须修复的3个关键点

### 1️⃣ 死亡Agent的最后Observation

**❌ 错误代码:**
```python
if self.agent_energies[agent] <= 0:
    terminations[agent] = True
    # 没有返回observation！或返回了错误shape的observation
```

**✅ 正确代码:**
```python
if self.agent_energies[agent] <= 0:
    # 必须先生成observation，再标记termination
    observations[agent] = self._get_observation(agent)  # ← 关键！
    terminations[agent] = True
```

### 2️⃣ 新生Agent的第一个Observation

**❌ 错误代码:**
```python
if spawn_condition:
    new_agent = "predator_5"
    self.agents.append(new_agent)
    self.agent_positions[new_agent] = position
    # 没有生成observation！
```

**✅ 正确代码:**
```python
if spawn_condition:
    new_agent = "predator_5"
    self.agents.append(new_agent)
    self.agent_positions[new_agent] = position
    self.agent_energies[new_agent] = 50.0

    # 必须为新agent生成observation
    observations[new_agent] = self._get_observation(new_agent)  # ← 关键！
    rewards[new_agent] = 0.0
    terminations[new_agent] = False
    truncations[new_agent] = False
```

### 3️⃣ _get_observation 方法必须总是返回相同Shape

**❌ 错误代码:**
```python
def _get_observation(self, agent_id):
    if agent_id not in self.agent_positions:
        return None  # 错误！
    # 或
    if some_condition:
        return np.zeros(100)  # 错误shape
    else:
        return np.zeros(370)  # 正确shape但不一致
```

**✅ 正确代码:**
```python
def _get_observation(self, agent_id):
    """总是返回shape (370,) 的observation"""

    # 获取期望shape
    expected_shape = self.observation_spaces[agent_id].shape  # (370,)

    # 异常情况：返回零observation但shape正确
    if agent_id not in self.agent_positions:
        return np.zeros(expected_shape, dtype=np.float32)

    # 正常情况：计算observation
    obs = self._compute_sensor_observation(agent_id)

    # 验证shape（开发阶段推荐）
    assert obs.shape == expected_shape, \
        f"Shape mismatch: expected {expected_shape}, got {obs.shape}"

    return obs
```

## 📝 完整的 step() 方法修复模式

```python
def step(self, actions):
    observations = {}
    rewards = {agent: 0.0 for agent in self.agents}
    terminations = {agent: False for agent in self.agents}
    truncations = {agent: False for agent in self.agents}
    infos = {agent: {} for agent in self.agents}

    # 1. 执行动作
    for agent, action in actions.items():
        self._execute_action(agent, action)

    # 2. 处理交互
    self._handle_interactions(rewards)

    # 3. ✅ 处理死亡 - 先生成observation，再标记termination
    dead_agents = []
    for agent in list(self.agents):
        if self.agent_energies[agent] <= 0:
            observations[agent] = self._get_observation(agent)  # ← 关键！
            terminations[agent] = True
            dead_agents.append(agent)

    # 4. 移除死亡agents
    for agent in dead_agents:
        self.agents.remove(agent)
        del self.agent_positions[agent]
        del self.agent_energies[agent]

    # 5. ✅ 处理繁殖 - 为新agents生成observation
    for agent in list(self.agents):
        if self.agent_energies[agent] >= 200:
            new_agent = self._get_available_id(agent)
            if new_agent:
                self.agents.append(new_agent)
                self.agent_positions[new_agent] = self._spawn_near(agent)
                self.agent_energies[new_agent] = 50.0

                # ✅ 为新agent生成observation
                observations[new_agent] = self._get_observation(new_agent)  # ← 关键！
                rewards[new_agent] = 0.0
                terminations[new_agent] = False
                truncations[new_agent] = False
                infos[new_agent] = {}

    # 6. ✅ 为所有存活agents生成observations
    for agent in self.agents:
        if agent not in observations:
            observations[agent] = self._get_observation(agent)

    return observations, rewards, terminations, truncations, infos
```

## ✅ 验证修复

运行以下检查：

```python
# 在环境代码末尾添加这个测试
if __name__ == "__main__":
    env = PredPreyGrass(config)

    for episode in range(5):
        obs, _ = env.reset()

        # 验证reset的shapes
        shapes = set(o.shape for o in obs.values())
        print(f"Episode {episode} reset shapes: {shapes}")
        assert len(shapes) == 1, "Reset返回的shapes不一致！"

        for step in range(100):
            actions = {a: env.action_spaces[a].sample() for a in env.agents}
            obs, *_ = env.step(actions)

            # 验证step的shapes
            shapes = set(o.shape for o in obs.values())
            assert len(shapes) == 1, f"Step {step}返回的shapes不一致: {shapes}"

        print(f"  ✅ Episode {episode}: 所有shapes一致")
```

## 🎯 检查清单

修复后，确认以下几点：

- [ ] 死亡agents返回observation（在标记termination之前）
- [ ] 新生agents返回observation
- [ ] `_get_observation()` 总是返回相同shape
- [ ] `_get_observation()` 有fallback处理异常情况
- [ ] 添加了shape验证（assert或try-except）
- [ ] 运行诊断脚本无错误
- [ ] 运行训练至少100步无错误

## 📚 相关文件

1. **`diagnose_observation_shapes.py`** - 运行这个找到问题所在
2. **`OBSERVATION_SHAPE_ISSUE.md`** - 详细的问题分析
3. **`environment_fix_template.py`** - 完整的修复示例代码
4. **`train_minimal_fixed.py`** - 训练脚本（callback已修复）

## 🚀 修复流程

```
1. 运行诊断脚本找到问题
   ↓
2. 修复 step() 中的死亡agent处理
   ↓
3. 修复 step() 中的新生agent处理
   ↓
4. 修复 _get_observation() 方法
   ↓
5. 添加shape验证
   ↓
6. 再次运行诊断脚本
   ↓
7. 运行训练脚本验证
```

## 💡 常见错误

| 错误 | 原因 | 修复 |
|------|------|------|
| 死亡agent无observation | 忘记调用`_get_observation()` | 在设置`terminations[agent]=True`前调用 |
| 新agent无observation | 忘记为新agent生成observation | 在append后立即生成observation |
| Shape (370, 1) vs (370,) | 返回了2D数组而不是1D | 使用`.flatten()`或正确构造1D数组 |
| None observation | 异常情况没有fallback | 添加try-except返回零observation |

## ⏰ 预计修复时间

- 简单情况（只需添加observation生成）：10-20分钟
- 中等情况（需要重构observation逻辑）：30-60分钟
- 复杂情况（predator/prey逻辑完全不同）：1-2小时

修复完成后记得提交代码！
