"""
诊断observation shape不一致问题
"""
from predpreygrass.rllib.base_environment.predpreygrass_rllib_env import PredPreyGrass
from predpreygrass.rllib.base_environment.config_env import config_env
import numpy as np


def diagnose_observation_shapes():
    """诊断环境中的observation shape问题"""

    print("="*80)
    print("Observation Shape 诊断工具")
    print("="*80)

    # 使用连续空间配置
    test_config = config_env.copy()
    test_config['enable_continuous_space'] = True
    test_config['max_steps'] = 200
    test_config['verbose_spawning'] = True
    test_config['verbose_engagement'] = False
    test_config['verbose_movement'] = False

    env = PredPreyGrass(test_config)

    print("\n1. 检查定义的observation spaces:")
    print("-" * 80)

    # 检查所有可能的agents的observation spaces
    predator_spaces = set()
    prey_spaces = set()

    for agent_id in env.possible_agents:
        obs_space = env.observation_spaces[agent_id]
        if "predator" in agent_id:
            predator_spaces.add(str(obs_space.shape))
            print(f"  {agent_id}: {obs_space.shape}")
        elif "prey" in agent_id:
            prey_spaces.add(str(obs_space.shape))
            print(f"  {agent_id}: {obs_space.shape}")

    print(f"\n  Predator observation shapes: {predator_spaces}")
    print(f"  Prey observation shapes: {prey_spaces}")

    if len(predator_spaces) > 1:
        print("  ❌ 警告: Predators有不同的observation shapes!")
    else:
        print("  ✅ Predators的observation shapes一致")

    if len(prey_spaces) > 1:
        print("  ❌ 警告: Prey有不同的observation shapes!")
    else:
        print("  ✅ Prey的observation shapes一致")

    print("\n2. 运行多个episodes，检查实际返回的observations:")
    print("-" * 80)

    shape_issues = []

    for episode in range(5):
        print(f"\nEpisode {episode + 1}:")
        obs, infos = env.reset()

        # 检查reset后的observations
        predator_obs_shapes = {}
        prey_obs_shapes = {}

        for agent_id, observation in obs.items():
            expected_shape = env.observation_spaces[agent_id].shape
            actual_shape = observation.shape

            if expected_shape != actual_shape:
                issue = f"  ❌ {agent_id}: expected {expected_shape}, got {actual_shape}"
                print(issue)
                shape_issues.append(issue)

            if "predator" in agent_id:
                predator_obs_shapes[agent_id] = actual_shape
            elif "prey" in agent_id:
                prey_obs_shapes[agent_id] = actual_shape

        # 检查同类型agents的shape是否一致
        unique_predator_shapes = set(predator_obs_shapes.values())
        unique_prey_shapes = set(prey_obs_shapes.values())

        print(f"  Initial Predator shapes: {unique_predator_shapes}")
        print(f"  Initial Prey shapes: {unique_prey_shapes}")

        # 运行若干步
        step_count = 0
        max_steps = 100

        while env.agents and step_count < max_steps:
            # 随机动作
            actions = {
                agent: env.action_spaces[agent].sample()
                for agent in env.agents
            }

            obs, rewards, terminations, truncations, infos = env.step(actions)
            step_count += 1

            # 检查返回的observations
            for agent_id, observation in obs.items():
                expected_shape = env.observation_spaces[agent_id].shape
                actual_shape = observation.shape

                if expected_shape != actual_shape:
                    issue = f"  ❌ Step {step_count}, {agent_id}: expected {expected_shape}, got {actual_shape}"
                    if terminations.get(agent_id, False):
                        issue += " (TERMINATED)"
                    if truncations.get(agent_id, False):
                        issue += " (TRUNCATED)"
                    print(issue)
                    shape_issues.append(issue)

            # 检查死亡和新生agents
            terminated_agents = [a for a, t in terminations.items() if t]
            if terminated_agents:
                print(f"  Step {step_count}: Terminated agents: {terminated_agents}")
                for agent in terminated_agents:
                    if agent in obs:
                        print(f"    {agent} last obs shape: {obs[agent].shape}")

            # 检查新出现的agents
            new_agents = [a for a in env.agents if a not in actions]
            if new_agents:
                print(f"  Step {step_count}: New agents: {new_agents}")
                for agent in new_agents:
                    if agent in obs:
                        print(f"    {agent} first obs shape: {obs[agent].shape}")

        print(f"  Episode完成，共{step_count}步")

    print("\n3. 总结:")
    print("-" * 80)

    if shape_issues:
        print(f"\n❌ 发现 {len(shape_issues)} 个shape不一致问题:")
        for issue in shape_issues[:10]:  # 只显示前10个
            print(issue)
        if len(shape_issues) > 10:
            print(f"  ... 还有 {len(shape_issues) - 10} 个问题")
    else:
        print("\n✅ 未发现observation shape不一致问题")

    print("\n4. 检查_get_observation方法:")
    print("-" * 80)

    # 检查是否有predator和prey特定的observation方法
    if hasattr(env, '_get_observation'):
        print("  环境有 _get_observation 方法")
    if hasattr(env, '_get_predator_observation'):
        print("  环境有 _get_predator_observation 方法")
    if hasattr(env, '_get_prey_observation'):
        print("  环境有 _get_prey_observation 方法")

    # 打印observation space的详细信息
    print("\n5. Observation Space 详细信息:")
    print("-" * 80)
    sample_predator = "predator_0"
    sample_prey = "prey_0"

    print(f"\n  {sample_predator}:")
    print(f"    Space: {env.observation_spaces[sample_predator]}")
    print(f"    Shape: {env.observation_spaces[sample_predator].shape}")
    print(f"    Dtype: {env.observation_spaces[sample_predator].dtype}")

    print(f"\n  {sample_prey}:")
    print(f"    Space: {env.observation_spaces[sample_prey]}")
    print(f"    Shape: {env.observation_spaces[sample_prey].shape}")
    print(f"    Dtype: {env.observation_spaces[sample_prey].dtype}")

    if env.observation_spaces[sample_predator].shape != env.observation_spaces[sample_prey].shape:
        print("\n  ⚠️  注意: Predator和Prey有不同的observation shapes")
        print("     这是正常的，只要同一policy内的shapes一致即可")
    else:
        print("\n  ✅ Predator和Prey的observation shapes相同")


if __name__ == "__main__":
    diagnose_observation_shapes()
