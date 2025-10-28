"""
PredPreyGrass环境修复模板
重点：确保observation shapes一致性

这个模板展示了如何正确处理动态agents的observations，
特别是死亡agents和新生agents的情况。
"""

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv


class PredPreyGrassFixed(ParallelEnv):
    """
    修复版PredPreyGrass环境

    关键修复点：
    1. 所有observations通过统一的方法生成
    2. 死亡agents返回正确shape的最后observation
    3. 新生agents返回正确shape的第一个observation
    4. 添加shape验证
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # 定义可能的agents
        self.possible_agents = [f"predator_{i}" for i in range(50)] + \
                               [f"prey_{i}" for i in range(50)]

        # Observation space配置
        # 连续空间: 30个传感器 × 12维 + 10维自身状态 = 370维
        self.obs_dim = 370

        # ... 其他初始化 ...

    @property
    def observation_spaces(self):
        """返回所有agents的observation spaces"""
        return {
            agent: spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.obs_dim,),
                dtype=np.float32
            )
            for agent in self.possible_agents
        }

    def observation_space(self, agent):
        """单个agent的observation space"""
        return self.observation_spaces[agent]

    def reset(self, seed=None, options=None):
        """重置环境"""
        if seed is not None:
            np.random.seed(seed)

        # 初始化agents
        self.agents = []
        self.agent_positions = {}
        self.agent_energies = {}

        # 添加初始agents
        initial_predators = 3
        initial_prey = 5

        for i in range(initial_predators):
            agent = f"predator_{i}"
            self.agents.append(agent)
            self.agent_positions[agent] = self._random_position()
            self.agent_energies[agent] = 100.0

        for i in range(initial_prey):
            agent = f"prey_{i}"
            self.agents.append(agent)
            self.agent_positions[agent] = self._random_position()
            self.agent_energies[agent] = 100.0

        # ✅ 关键：使用统一的方法生成所有observations
        observations = {
            agent: self._get_observation(agent)
            for agent in self.agents
        }

        infos = {agent: {} for agent in self.agents}

        # ✅ 验证所有observations的shape
        self._validate_observations(observations)

        return observations, infos

    def step(self, actions):
        """执行一步"""
        observations = {}
        rewards = {agent: 0.0 for agent in self.agents}
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: False for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        # 1. 执行动作
        for agent, action in actions.items():
            if agent in self.agents:
                self._execute_action(agent, action)
                rewards[agent] -= 0.1  # 移动成本

        # 2. 处理交互（捕食等）
        self._handle_interactions(rewards)

        # 3. ✅ 处理死亡agents - 关键修复点！
        dead_agents = []
        for agent in list(self.agents):
            if self.agent_energies[agent] <= 0:
                dead_agents.append(agent)
                terminations[agent] = True
                # ✅ 重要：死亡agent必须返回正确shape的最后observation
                observations[agent] = self._get_observation(agent)

        # 4. 从活跃列表中移除死亡agents
        for agent in dead_agents:
            if agent in self.agents:
                self.agents.remove(agent)
            # 清理数据
            if agent in self.agent_positions:
                del self.agent_positions[agent]
            if agent in self.agent_energies:
                del self.agent_energies[agent]

        # 5. ✅ 处理agent繁殖/生成 - 关键修复点！
        newly_spawned = []
        for agent in list(self.agents):
            if self.agent_energies[agent] >= 200:  # 繁殖阈值
                # 找到可用的agent ID
                new_agent = self._get_next_available_agent_id(agent)
                if new_agent:
                    newly_spawned.append(new_agent)
                    self.agents.append(new_agent)

                    # 初始化新agent
                    self.agent_positions[new_agent] = self._spawn_near(agent)
                    self.agent_energies[new_agent] = 50.0

                    # 消耗父agent的能量
                    self.agent_energies[agent] -= 100

                    # ✅ 重要：新生agent必须返回正确shape的observation
                    observations[new_agent] = self._get_observation(new_agent)
                    rewards[new_agent] = 0.0
                    terminations[new_agent] = False
                    truncations[new_agent] = False
                    infos[new_agent] = {'just_spawned': True}

        # 6. ✅ 为所有存活的agents生成observations
        for agent in self.agents:
            if agent not in observations:  # 避免重复
                observations[agent] = self._get_observation(agent)

        # 7. ✅ 验证所有observations的shape
        self._validate_observations(observations)

        # 8. 检查episode是否应该结束
        self.timestep += 1
        if self.timestep >= self.max_steps:
            truncations = {agent: True for agent in self.agents}

        return observations, rewards, terminations, truncations, infos

    def _get_observation(self, agent_id):
        """
        ✅ 核心方法：生成observation

        这个方法必须总是返回相同shape的observation，
        无论agent的状态如何（活着/死亡/新生）
        """
        # 获取期望的shape
        expected_shape = self.observation_spaces[agent_id].shape

        try:
            # 如果agent不在位置字典中（已死亡或异常情况）
            if agent_id not in self.agent_positions:
                # 返回零observation，但shape必须正确
                return np.zeros(expected_shape, dtype=np.float32)

            # 正常情况：计算observation
            obs = self._compute_sensor_observation(agent_id)

            # ✅ 验证shape
            if obs.shape != expected_shape:
                print(f"Warning: Observation shape mismatch for {agent_id}")
                print(f"  Expected: {expected_shape}, Got: {obs.shape}")
                # 返回正确shape的零observation
                return np.zeros(expected_shape, dtype=np.float32)

            return obs

        except Exception as e:
            print(f"Error computing observation for {agent_id}: {e}")
            # 紧急fallback：返回正确shape的零observation
            return np.zeros(expected_shape, dtype=np.float32)

    def _compute_sensor_observation(self, agent_id):
        """
        计算基于传感器的observation

        返回: shape (370,) 的numpy array
        - 前360维: 30个传感器 × 12维特征
        - 后10维: 自身状态
        """
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        if agent_id not in self.agent_positions:
            return obs

        # 获取agent信息
        pos = self.agent_positions[agent_id]
        energy = self.agent_energies.get(agent_id, 0.0)

        # 1. 传感器读数 (360维)
        num_sensors = 30
        features_per_sensor = 12  # 距离、类型等

        for i in range(num_sensors):
            angle = (i / num_sensors) * 2 * np.pi
            sensor_reading = self._get_sensor_reading(agent_id, angle)

            start_idx = i * features_per_sensor
            end_idx = start_idx + features_per_sensor
            obs[start_idx:end_idx] = sensor_reading

        # 2. 自身状态 (10维)
        self_state_idx = num_sensors * features_per_sensor
        obs[self_state_idx] = energy / 200.0  # 归一化
        obs[self_state_idx + 1] = pos[0] / 1000.0  # 归一化x
        obs[self_state_idx + 2] = pos[1] / 1000.0  # 归一化y
        # ... 其他自身状态 ...

        # ✅ 确保返回的是float32 numpy array
        return obs.astype(np.float32)

    def _get_sensor_reading(self, agent_id, angle):
        """
        获取单个传感器的读数

        返回: shape (12,) 的numpy array
        """
        reading = np.zeros(12, dtype=np.float32)

        # ... 传感器逻辑 ...
        # 检测距离、物体类型等

        return reading

    def _validate_observations(self, observations):
        """
        ✅ 验证observations的shape是否正确

        在开发/调试阶段非常有用，可以快速发现shape问题
        """
        for agent_id, obs in observations.items():
            expected_shape = self.observation_spaces[agent_id].shape

            if not isinstance(obs, np.ndarray):
                raise TypeError(
                    f"Observation for {agent_id} is not numpy array: "
                    f"type={type(obs)}"
                )

            if obs.shape != expected_shape:
                raise ValueError(
                    f"Observation shape mismatch for {agent_id}: "
                    f"expected {expected_shape}, got {obs.shape}"
                )

            if obs.dtype != np.float32:
                print(f"Warning: Observation dtype for {agent_id} is {obs.dtype}, "
                      f"expected float32")

    def _get_next_available_agent_id(self, parent_agent):
        """找到下一个可用的agent ID"""
        agent_type = "predator" if "predator" in parent_agent else "prey"

        for i in range(50):
            candidate = f"{agent_type}_{i}"
            if candidate in self.possible_agents and candidate not in self.agents:
                return candidate

        return None

    def _random_position(self):
        """生成随机位置"""
        return np.array([
            np.random.uniform(0, 1000),
            np.random.uniform(0, 1000)
        ], dtype=np.float32)

    def _spawn_near(self, parent_agent):
        """在父agent附近生成新位置"""
        parent_pos = self.agent_positions[parent_agent]
        offset = np.random.uniform(-50, 50, size=2)
        new_pos = parent_pos + offset
        return np.clip(new_pos, 0, 1000).astype(np.float32)

    def _execute_action(self, agent, action):
        """执行agent的动作"""
        # ... 动作执行逻辑 ...
        pass

    def _handle_interactions(self, rewards):
        """处理agents之间的交互"""
        # ... 交互逻辑 ...
        pass


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    """测试修复后的环境"""

    config = {
        'enable_continuous_space': True,
        'max_steps': 200,
    }

    env = PredPreyGrassFixed(config)

    print("测试环境的observation shapes...")

    # 测试reset
    obs, infos = env.reset(seed=42)
    print(f"\nReset返回 {len(obs)} 个observations")

    # 验证shapes
    shapes = {agent: o.shape for agent, o in obs.items()}
    unique_shapes = set(shapes.values())
    print(f"Unique shapes: {unique_shapes}")

    if len(unique_shapes) == 1:
        print("✅ Reset: 所有observations的shape一致")
    else:
        print("❌ Reset: Observations的shapes不一致!")
        for agent, shape in shapes.items():
            print(f"  {agent}: {shape}")

    # 测试多步
    for step in range(100):
        actions = {
            agent: env.action_spaces[agent].sample()
            for agent in env.agents
        }

        obs, rewards, terms, truncs, infos = env.step(actions)

        # 检查shapes
        shapes = {agent: o.shape for agent, o in obs.items()}
        unique_shapes = set(shapes.values())

        if len(unique_shapes) != 1:
            print(f"\n❌ Step {step}: Shapes不一致!")
            for agent, shape in shapes.items():
                status = ""
                if terms.get(agent, False):
                    status += " [TERMINATED]"
                if truncs.get(agent, False):
                    status += " [TRUNCATED]"
                if infos.get(agent, {}).get('just_spawned', False):
                    status += " [SPAWNED]"
                print(f"  {agent}: {shape}{status}")
            break

        # 显示进度
        if (step + 1) % 20 == 0:
            print(f"Step {step + 1}: {len(env.agents)} agents, "
                  f"shapes={unique_shapes}")

    else:
        print("\n✅ 所有100步的observation shapes都一致!")
