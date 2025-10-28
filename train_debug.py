"""
调试版训练代码 - 详细打印episode对象结构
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


class DebugCallback(RLlibCallback):
    """详细调试回调 - 打印episode对象的所有属性和方法"""

    def __init__(self):
        super().__init__()
        self.episode_count = 0

    def on_episode_end(self, *, episode, env_runner=None, env_index=None, **kwargs):
        """详细打印episode对象结构"""
        self.episode_count += 1

        print("\n" + "="*80)
        print(f"[DEBUG] Episode #{self.episode_count} 结束")
        print("="*80)

        # 1. 打印episode对象类型
        print(f"\n1. Episode对象类型:")
        print(f"   type(episode) = {type(episode)}")
        print(f"   类名: {episode.__class__.__name__}")
        print(f"   模块: {episode.__class__.__module__}")

        # 2. 打印所有可用属性
        print(f"\n2. Episode对象的所有属性:")
        all_attrs = dir(episode)
        public_attrs = [a for a in all_attrs if not a.startswith('_')]
        print(f"   公共属性数量: {len(public_attrs)}")
        for attr in sorted(public_attrs)[:20]:  # 只打印前20个
            try:
                value = getattr(episode, attr)
                if not callable(value):
                    print(f"   - {attr}: {type(value).__name__}")
            except:
                print(f"   - {attr}: (无法访问)")

        # 3. 打印所有可用方法
        print(f"\n3. Episode对象的所有方法:")
        methods = [a for a in all_attrs if not a.startswith('_') and callable(getattr(episode, a, None))]
        print(f"   方法数量: {len(methods)}")
        for method in sorted(methods)[:20]:  # 只打印前20个
            print(f"   - {method}()")

        # 4. 检查关键属性
        print(f"\n4. 检查关键属性:")
        key_attrs = ['agent_ids', 'id_', 'agent_episodes', 'env_t_started', 'env_t']
        for attr in key_attrs:
            if hasattr(episode, attr):
                try:
                    value = getattr(episode, attr)
                    if attr == 'agent_ids':
                        print(f"   ✅ {attr}: {value} (类型: {type(value).__name__})")
                    elif attr == 'agent_episodes':
                        print(f"   ✅ {attr}: (类型: {type(value).__name__}, 键: {list(value.keys())[:5]})")
                    else:
                        print(f"   ✅ {attr}: {value}")
                except Exception as e:
                    print(f"   ❌ {attr}: 访问出错 - {e}")
            else:
                print(f"   ❌ {attr}: 不存在")

        # 5. 尝试访问agent_episodes
        print(f"\n5. 尝试访问agent_episodes:")
        if hasattr(episode, 'agent_episodes'):
            try:
                agent_episodes = episode.agent_episodes
                print(f"   agent_episodes类型: {type(agent_episodes)}")
                print(f"   agent数量: {len(agent_episodes)}")

                # 检查第一个agent
                if len(agent_episodes) > 0:
                    first_agent = list(agent_episodes.keys())[0]
                    single_episode = agent_episodes[first_agent]
                    print(f"\n   第一个agent: {first_agent}")
                    print(f"   SingleAgentEpisode类型: {type(single_episode)}")
                    print(f"   可用方法: {[m for m in dir(single_episode) if not m.startswith('_') and callable(getattr(single_episode, m))][:10]}")

                    # 尝试获取奖励
                    if hasattr(single_episode, 'get_return'):
                        total_reward = single_episode.get_return()
                        print(f"   ✅ 可以使用 get_return(): {total_reward}")

                    if hasattr(single_episode, 'rewards'):
                        rewards = single_episode.rewards
                        print(f"   ✅ 可以访问 rewards 属性: {type(rewards)}, 长度={len(rewards) if hasattr(rewards, '__len__') else 'N/A'}")
            except Exception as e:
                print(f"   ❌ 访问agent_episodes出错: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"   ❌ episode对象没有agent_episodes属性")

        # 6. 尝试旧API方法（预期会失败）
        print(f"\n6. 尝试旧API方法:")
        old_methods = ['get_return_for_agent', 'get_rewards', 'get_return']
        for method in old_methods:
            if hasattr(episode, method):
                print(f"   ✅ {method} 存在")
                try:
                    if method == 'get_return':
                        result = getattr(episode, method)()
                        print(f"      调用成功: {result}")
                except Exception as e:
                    print(f"      调用失败: {e}")
            else:
                print(f"   ❌ {method} 不存在")

        # 7. 获取环境信息
        print(f"\n7. 环境信息:")
        if env_runner is not None:
            try:
                if hasattr(env_runner.env, 'envs') and env_index is not None:
                    env = env_runner.env.envs[env_index]
                else:
                    env = env_runner.env

                if hasattr(env, 'unwrapped'):
                    env = env.unwrapped

                predators = sum(1 for a in env.agents if "predator" in a)
                prey = sum(1 for a in env.agents if "prey" in a)
                print(f"   最终种群: {predators} predators, {prey} prey")
                print(f"   总agent数: {len(env.agents)}")
            except Exception as e:
                print(f"   获取环境信息失败: {e}")

        print("\n" + "="*80 + "\n")


def env_creator(config):
    return PredPreyGrass(config or config_env)


def policy_mapping_fn(agent_id, *args, **kwargs):
    if "predator" in agent_id:
        return "predator_policy"
    elif "prey" in agent_id:
        return "prey_policy"
    return None


if __name__ == "__main__":
    print("\n" + "="*80)
    print("调试模式 - 详细打印episode对象结构")
    print("="*80 + "\n")

    register_env("PredPreyGrass", env_creator)

    ray.shutdown()
    ray.init(log_to_driver=True, ignore_reinit_error=True)

    # 使用连续空间配置
    test_config = config_env.copy()
    test_config['enable_continuous_space'] = True
    test_config['max_steps'] = 50  # 缩短episode长度，快速测试
    test_config['verbose_spawning'] = False
    test_config['verbose_engagement'] = False
    test_config['verbose_movement'] = False

    sample_env = env_creator(test_config)

    obs_space_pred = sample_env.observation_spaces["predator_0"]
    act_space_pred = sample_env.action_spaces["predator_0"]
    obs_space_prey = sample_env.observation_spaces["prey_0"]
    act_space_prey = sample_env.action_spaces["prey_0"]

    print(f"观察空间: {obs_space_pred}")
    print(f"动作空间: {act_space_pred}\n")

    # MLP网络配置（连续空间）
    model_config = {
        "fcnet_hiddens": [128, 128],
        "fcnet_activation": "relu",
        "vf_share_layers": False,
    }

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
            train_batch_size_per_learner=256,  # 减小batch size加快测试
            minibatch_size=64,
            num_epochs=5,
            gamma=0.99,
            lr=0.0003,
        )
        .rl_module(rl_module_spec=multi_module_spec)
        .env_runners(
            num_env_runners=1,  # 只用1个worker
            num_envs_per_env_runner=1,
            num_cpus_per_env_runner=1,
        )
        .resources(num_cpus_for_main_process=1)
        .callbacks(DebugCallback)  # 使用调试回调
        .debugging(log_level="ERROR")  # 减少其他日志
    )

    print("构建算法...\n")
    algo = ppo_config.build()

    print("开始训练（只运行1次迭代用于调试）...\n")

    try:
        result = algo.train()
        print("\n✅ 训练迭代完成！")
        print(f"采样到的episodes: {result['env_runners'].get('episodes_this_iter', 0)}")

    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()

    finally:
        print("\n清理资源...")
        algo.stop()
        ray.shutdown()
        print("完成!")
