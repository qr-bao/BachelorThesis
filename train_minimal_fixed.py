"""
修复版训练代码 - 使用Ray RLlib 2.50.0新API
"""
from predpreygrass.rllib.base_environment.predpreygrass_rllib_env import PredPreyGrass
from predpreygrass.rllib.base_environment.config_env import config_env

import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.tune.registry import register_env
import numpy as np


class AgentLifecycleMonitor(RLlibCallback):
    """
    监控agent生命周期的回调 - 修复版（使用新API）
    """

    def __init__(self):
        super().__init__()
        self.episode_count = 0
        self.agent_lifecycle = {}  # 追踪每个agent的生命历程

    def on_episode_end(self, *, episode, env_runner=None, env_index=None, **kwargs):
        """
        Episode结束时的回调

        新API说明:
        - episode: MultiAgentEpisode对象
        - episode.agent_episodes: Dict[AgentID, SingleAgentEpisode]
        - SingleAgentEpisode.get_return(): 获取该agent的总奖励
        - SingleAgentEpisode.rewards: 获取该agent的奖励序列
        """
        self.episode_count += 1

        # 使用新API访问agent数据
        if not hasattr(episode, 'agent_episodes'):
            print(f"警告: episode对象没有agent_episodes属性，可能使用了旧API")
            return

        predator_rewards = []
        prey_rewards = []
        predator_count = 0
        prey_count = 0

        # 遍历所有agent的episode数据
        for agent_id, single_agent_episode in episode.agent_episodes.items():
            # ✅ 新API: 使用SingleAgentEpisode.get_return()获取总奖励
            agent_total_reward = single_agent_episode.get_return()

            # 根据agent类型分类统计
            if "predator" in agent_id:
                predator_rewards.append(agent_total_reward)
                predator_count += 1
            elif "prey" in agent_id:
                prey_rewards.append(agent_total_reward)
                prey_count += 1

            # 记录agent生命历程
            if agent_id not in self.agent_lifecycle:
                self.agent_lifecycle[agent_id] = {
                    'births': 0,
                    'total_rewards': [],
                }
            self.agent_lifecycle[agent_id]['births'] += 1
            self.agent_lifecycle[agent_id]['total_rewards'].append(agent_total_reward)

        # 计算平均奖励
        avg_predator_reward = np.mean(predator_rewards) if predator_rewards else 0.0
        avg_prey_reward = np.mean(prey_rewards) if prey_rewards else 0.0

        # 获取环境信息（如果可用）
        final_predators = 0
        final_prey = 0
        if env_runner is not None:
            try:
                # 获取环境实例
                if hasattr(env_runner.env, 'envs') and env_index is not None:
                    env = env_runner.env.envs[env_index]
                else:
                    env = env_runner.env

                # 获取unwrapped环境
                if hasattr(env, 'unwrapped'):
                    env = env.unwrapped

                # 统计最终种群
                if hasattr(env, 'agents'):
                    final_predators = sum(1 for a in env.agents if "predator" in a)
                    final_prey = sum(1 for a in env.agents if "prey" in a)
            except Exception as e:
                print(f"获取环境信息失败: {e}")

        # 打印统计信息
        print(f"\n{'='*80}")
        print(f"Episode #{self.episode_count} 完成")
        print(f"{'='*80}")
        print(f"参与的Agent数量:")
        print(f"  - Predators: {predator_count}")
        print(f"  - Prey: {prey_count}")
        print(f"\n平均奖励:")
        print(f"  - Avg Predator Reward: {avg_predator_reward:.2f}")
        print(f"  - Avg Prey Reward: {avg_prey_reward:.2f}")
        print(f"\n最终种群:")
        print(f"  - Final Predators: {final_predators}")
        print(f"  - Final Prey: {final_prey}")
        print(f"{'='*80}\n")

        # 可选: 记录到episode的自定义指标
        # 注意: 在新API中，使用episode.add_custom_metrics()
        try:
            # 这些指标会出现在训练结果中
            episode.custom_metrics['avg_predator_reward'] = avg_predator_reward
            episode.custom_metrics['avg_prey_reward'] = avg_prey_reward
            episode.custom_metrics['predator_count'] = predator_count
            episode.custom_metrics['prey_count'] = prey_count
            episode.custom_metrics['final_predators'] = final_predators
            episode.custom_metrics['final_prey'] = final_prey
        except AttributeError:
            # 如果custom_metrics不可用，忽略
            pass


def env_creator(config):
    return PredPreyGrass(config or config_env)


def policy_mapping_fn(agent_id, *args, **kwargs):
    """映射agent到对应的policy"""
    if "predator" in agent_id:
        return "predator_policy"
    elif "prey" in agent_id:
        return "prey_policy"
    return None


if __name__ == "__main__":
    print("\n" + "="*80)
    print("修复版训练脚本 - 使用Ray RLlib 2.50.0新API")
    print("="*80 + "\n")

    # 注册环境
    register_env("PredPreyGrass", env_creator)

    # 初始化Ray
    ray.shutdown()
    ray.init(log_to_driver=True, ignore_reinit_error=True)

    # 使用连续空间配置
    test_config = config_env.copy()
    test_config['enable_continuous_space'] = True
    test_config['max_steps'] = 200
    test_config['verbose_spawning'] = False
    test_config['verbose_engagement'] = False
    test_config['verbose_movement'] = False

    # 创建环境实例获取空间
    sample_env = env_creator(test_config)

    obs_space_pred = sample_env.observation_spaces["predator_0"]
    act_space_pred = sample_env.action_spaces["predator_0"]
    obs_space_prey = sample_env.observation_spaces["prey_0"]
    act_space_prey = sample_env.action_spaces["prey_0"]

    print(f"观察空间 (Predator): {obs_space_pred}")
    print(f"动作空间 (Predator): {act_space_pred}")
    print(f"观察空间 (Prey): {obs_space_prey}")
    print(f"动作空间 (Prey): {act_space_prey}\n")

    # MLP网络配置
    model_config = {
        "fcnet_hiddens": [256, 256],
        "fcnet_activation": "relu",
        "vf_share_layers": False,
    }

    # 配置多个RL模块
    multi_module_spec = MultiRLModuleSpec(
        rl_module_specs={
            "predator_policy": RLModuleSpec(
                module_class=DefaultPPOTorchRLModule,
                observation_space=obs_space_pred,
                action_space=act_space_pred,
                inference_only=False,
                model_config=model_config,
                catalog_class=None,
            ),
            "prey_policy": RLModuleSpec(
                module_class=DefaultPPOTorchRLModule,
                observation_space=obs_space_prey,
                action_space=act_space_prey,
                inference_only=False,
                model_config=model_config,
                catalog_class=None,
            ),
        }
    )

    # 配置PPO算法
    ppo_config = (
        PPOConfig()
        .environment(env="PredPreyGrass", env_config=test_config)
        .framework("torch")
        .multi_agent(
            policies={
                "predator_policy": (None, obs_space_pred, act_space_pred, {}),
                "prey_policy": (None, obs_space_prey, act_space_prey, {}),
            },
            policy_mapping_fn=policy_mapping_fn,
        )
        .learners(num_gpus_per_learner=0, num_learners=1)
        .training(
            train_batch_size_per_learner=2000,
            minibatch_size=128,
            num_epochs=10,
            gamma=0.99,
            lr=0.0003,
            entropy_coeff=0.01,
            clip_param=0.2,
        )
        .rl_module(rl_module_spec=multi_module_spec)
        .env_runners(
            num_env_runners=2,
            num_envs_per_env_runner=1,
            num_cpus_per_env_runner=1,
        )
        .resources(num_cpus_for_main_process=1)
        .callbacks(AgentLifecycleMonitor)  # ✅ 使用修复后的回调
        .debugging(log_level="WARN")
    )

    print("构建PPO算法...\n")
    algo = ppo_config.build()

    print("开始训练...\n")
    print("训练配置:")
    print(f"  - 迭代次数: 10")
    print(f"  - Env runners: 2")
    print(f"  - 批大小: 2000")
    print(f"  - Mini-batch大小: 128")
    print(f"  - Episode最大步数: {test_config['max_steps']}\n")

    try:
        for iteration in range(1, 11):
            print(f"\n{'='*80}")
            print(f"开始迭代 {iteration}/10")
            print(f"{'='*80}")

            result = algo.train()

            # 打印训练指标
            print(f"\n[迭代 {iteration}] 训练指标:")

            # 环境统计
            env_runners_info = result.get('env_runners', {})
            print(f"  Episodes: {env_runners_info.get('episodes_this_iter', 0)}")
            print(f"  Timesteps: {env_runners_info.get('num_env_steps_sampled_this_iter', 0)}")

            # 自定义指标（来自回调）
            custom_metrics = env_runners_info.get('custom_metrics', {})
            if custom_metrics:
                print(f"  Avg Predator Reward: {custom_metrics.get('avg_predator_reward', 0):.2f}")
                print(f"  Avg Prey Reward: {custom_metrics.get('avg_prey_reward', 0):.2f}")
                print(f"  Predator Count: {custom_metrics.get('predator_count', 0):.0f}")
                print(f"  Prey Count: {custom_metrics.get('prey_count', 0):.0f}")

            # 策略奖励
            predator_reward = result.get('env_runners', {}).get('policy_reward_mean', {}).get('predator_policy', 0)
            prey_reward = result.get('env_runners', {}).get('policy_reward_mean', {}).get('prey_policy', 0)
            print(f"  Policy Rewards:")
            print(f"    - Predator: {predator_reward:.2f}")
            print(f"    - Prey: {prey_reward:.2f}")

            # 学习器信息
            learner_info = result.get('learners', {})
            if 'default_policy' in learner_info:
                print(f"  Learning rate: {learner_info['default_policy'].get('learning_rate', 0):.6f}")

    except KeyboardInterrupt:
        print("\n训练被用户中断")
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n清理资源...")
        algo.stop()
        ray.shutdown()
        print("完成!")
