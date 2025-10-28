# Observation Shape 不一致问题分析

## 错误信息

```
ValueError: all input arrays must have the same shape
```

**发生位置**: RLlib的connector pipeline在批处理observations时
**根本原因**: 同一个policy的不同agents返回了不同shape的observations

## 问题分析

### RLlib的Batching机制

RLlib在训练时会将同一policy的多个agents的experiences批处理到一起：

```python
# 对于predator_policy，RLlib会尝试：
predator_obs_batch = np.stack([
    obs["predator_0"],  # shape: (370,)
    obs["predator_1"],  # shape: (370,)
    obs["predator_2"],  # shape: (???,)  ← 如果这里shape不同，就会报错！
])
```

`np.stack()` 要求所有输入数组有相同的shape，否则会抛出此错误。

### 常见原因

在动态agent环境中，这个问题通常由以下情况引起：

#### 1. 死亡Agent的最后Observation

当agent死亡时，环境需要返回该agent的最后一个observation：

```python
# ❌ 错误示例
if agent_energy <= 0:
    terminations[agent] = True
    observations[agent] = None  # 错误！返回None
    # 或
    observations[agent] = np.zeros(100)  # 错误！shape不对

# ✅ 正确示例
if agent_energy <= 0:
    terminations[agent] = True
    observations[agent] = self._get_observation(agent)  # 确保shape正确
```

#### 2. 新生Agent的第一个Observation

新生成的agent也需要正确的observation：

```python
# ✅ 正确示例
if spawn_new_agent:
    new_agent = "predator_5"
    self.agents.append(new_agent)
    # 初始化agent的状态
    self.agent_positions[new_agent] = spawn_position
    self.agent_energies[new_agent] = initial_energy
    # 生成正确shape的observation
    observations[new_agent] = self._get_observation(new_agent)
```

#### 3. 不同类型Agent使用了不同的Observation逻辑

如果predator和prey有不同的observation计算方法：

```python
def _get_observation(self, agent_id):
    if "predator" in agent_id:
        return self._get_predator_observation(agent_id)  # 必须返回(370,)
    else:
        return self._get_prey_observation(agent_id)      # 必须返回(370,)

def _get_predator_observation(self, agent_id):
    # 确保总是返回正确的shape
    obs = np.zeros(370, dtype=np.float32)
    # ... 填充observation
    return obs

def _get_prey_observation(self, agent_id):
    # 确保返回相同的shape
    obs = np.zeros(370, dtype=np.float32)
    # ... 填充observation
    return obs
```

#### 4. 边界情况处理不当

```python
def _get_observation(self, agent_id):
    # ❌ 错误：某些情况下可能返回不同shape
    if agent_id not in self.agent_positions:
        return np.zeros(100)  # 错误的fallback shape

    # ✅ 正确：总是返回一致的shape
    if agent_id not in self.agent_positions:
        return np.zeros(370, dtype=np.float32)  # 正确的shape

    # 正常情况
    obs = self._compute_sensor_readings(agent_id)
    return obs
```

## 诊断步骤

### 1. 运行诊断脚本

```bash
python diagnose_observation_shapes.py
```

这个脚本会：
- 检查所有agents的定义的observation spaces
- 运行多个episodes，检查实际返回的observations
- 识别哪些agents在哪些时刻返回了错误shape的observations
- 特别关注死亡和新生agents

### 2. 查看诊断输出

重点关注：
- "❌" 标记的shape不匹配问题
- 标记为 "(TERMINATED)" 的observations - 这些是死亡agents的最后observations
- "New agents" - 新生agents的第一个observations

### 3. 定位问题代码

根据诊断输出，在环境代码中查找：

```python
# 搜索关键代码段：
# 1. agent死亡处理
grep -n "terminations\[" predpreygrass_rllib_env.py

# 2. agent生成处理
grep -n "self.agents.append" predpreygrass_rllib_env.py

# 3. observation生成
grep -n "_get_observation" predpreygrass_rllib_env.py
```

## 修复方案

### 方案1: 统一Observation生成

在`step()`方法中，确保所有observation都通过同一个方法生成：

```python
def step(self, actions):
    observations = {}
    terminations = {}
    truncations = {}
    rewards = {}

    # ... 环境逻辑 ...

    # ✅ 关键：对所有agents（包括死亡和新生的）都使用相同的方法
    for agent in list(self.agents):
        if agent in terminations and terminations[agent]:
            # 死亡agent也要返回正确shape的observation
            observations[agent] = self._get_observation(agent)
        else:
            observations[agent] = self._get_observation(agent)

    # 新生agents
    for agent in newly_spawned_agents:
        observations[agent] = self._get_observation(agent)

    return observations, rewards, terminations, truncations, infos
```

### 方案2: 添加Shape验证

在observation生成方法中添加断言：

```python
def _get_observation(self, agent_id):
    """生成observation，确保shape正确"""

    # 获取期望的shape
    expected_shape = self.observation_spaces[agent_id].shape

    # 生成observation
    obs = self._compute_observation(agent_id)

    # ✅ 验证shape
    assert obs.shape == expected_shape, \
        f"Observation shape mismatch for {agent_id}: " \
        f"expected {expected_shape}, got {obs.shape}"

    return obs
```

### 方案3: 对Predator和Prey使用不同的Observation Spaces（如果确实需要）

如果predator和prey真的需要不同的observations：

```python
def observation_space(self, agent):
    """为不同类型的agents返回不同的observation spaces"""
    if "predator" in agent:
        return Box(low=-np.inf, high=np.inf, shape=(370,), dtype=np.float32)
    else:
        return Box(low=-np.inf, high=np.inf, shape=(370,), dtype=np.float32)
```

**注意**: 如果修改这个，必须确保：
- 所有predators返回shape (370,)
- 所有prey返回shape (370,)
- 它们由不同的policies处理

### 方案4: 安全的Fallback Observation

对于异常情况，提供安全的fallback：

```python
def _get_observation(self, agent_id):
    """安全的observation生成"""
    try:
        # 正常observation计算
        if agent_id in self.agent_positions:
            return self._compute_sensor_observation(agent_id)
        else:
            # Fallback: 返回零observation，但shape正确
            return np.zeros(
                self.observation_spaces[agent_id].shape,
                dtype=self.observation_spaces[agent_id].dtype
            )
    except Exception as e:
        print(f"Warning: Error computing observation for {agent_id}: {e}")
        # 紧急fallback
        return np.zeros(
            self.observation_spaces[agent_id].shape,
            dtype=self.observation_spaces[agent_id].dtype
        )
```

## 检查清单

在修复后，验证以下几点：

- [ ] 所有predators的observations都是相同的shape
- [ ] 所有prey的observations都是相同的shape
- [ ] 死亡agents返回的最后observation shape正确
- [ ] 新生agents返回的第一个observation shape正确
- [ ] `reset()`返回的observations shape正确
- [ ] `step()`返回的observations shape正确
- [ ] 运行诊断脚本没有错误
- [ ] 训练可以正常运行至少100步

## 常见Pitfall

### Pitfall 1: 条件分支返回不同Shape

```python
# ❌ 错误
def _get_observation(self, agent_id):
    if some_condition:
        return np.zeros(370)  # shape: (370,)
    else:
        return np.zeros((370, 1))  # shape: (370, 1) - 不同！

# ✅ 正确
def _get_observation(self, agent_id):
    obs = np.zeros(370, dtype=np.float32)  # 总是 (370,)
    # ... 填充数据
    return obs
```

### Pitfall 2: 死亡Agent不返回Observation

```python
# ❌ 错误
if agent_energy <= 0:
    terminations[agent] = True
    # 没有设置 observations[agent]！

# ✅ 正确
if agent_energy <= 0:
    observations[agent] = self._get_observation(agent)
    terminations[agent] = True
```

### Pitfall 3: List vs Array

```python
# ❌ 错误
def _get_observation(self, agent_id):
    return [1, 2, 3, ...]  # 返回list

# ✅ 正确
def _get_observation(self, agent_id):
    return np.array([1, 2, 3, ...], dtype=np.float32)  # 返回numpy array
```

## 下一步

1. **运行诊断**: `python diagnose_observation_shapes.py`
2. **定位问题**: 查看哪些agents在何时返回了错误shape
3. **修复代码**: 根据上述方案修复环境代码
4. **验证修复**: 再次运行诊断脚本
5. **测试训练**: 运行训练脚本验证问题已解决

## 相关文件

- `diagnose_observation_shapes.py` - 诊断脚本
- `predpreygrass_rllib_env.py` - 环境代码（需要修复）
- `train_minimal_fixed.py` - 训练脚本（callback已修复）
