"""Complete_Project —— 三套爬梯工程（主方法 / 单智能体 HPPO / 多智能体 PPO）的统一入口。

对外只暴露四件事：
* :func:`complete.config.load_config` —— 换实验 = 换一份 json；
* :func:`complete.seeds.seed_everything` —— 一个种子贯穿控制器与 Supervisor；
* :func:`complete.registry.load_adapter` —— 按名字取适配器；
* :func:`complete.stats.aggregate` —— 跨种子聚合 + Wilson 区间。
"""

__version__ = "1.0.0"
