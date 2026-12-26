import sys
import os
import json
# 添加项目路径到系统路径
_conda = os.environ.get("LADDER_CONDA_PREFIX", r"D:\Annaconda\annaconda\envs\webots")
_extra = [
    _conda,
    rf"{_conda}\Library\mingw-w64\bin",
    rf"{_conda}\Library\usr\bin",
    rf"{_conda}\Library\bin",
    rf"{_conda}\Scripts",
    rf"{_conda}\bin",
]
os.environ["PATH"] = ";".join(_extra) + ";" + os.environ.get("PATH", "")

_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CUR_DIR, os.pardir, os.pardir))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _apply_webots_pilot_defaults():
    """Load the active pilot config before importing PPO_episoid_1.

    Webots may launch the controller process without inheriting environment
    variables from the user's shell.  The JSON file is therefore the default
    selection mechanism for GUI-launched runs.  Explicit environment
    variables still take precedence, which keeps CLI reproduction possible.
    """
    cfg_path = os.environ.get("LADDER_RUN_CONFIG") or os.path.join(
        _PROJECT_ROOT, "python_scripts", "PPO", "pilot_config.json")
    try:
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        return
    mapping = {
        "LADDER_METHOD": "method",
        "LADDER_SEED": "seed",
        "LADDER_ENV_SEED": "env_seed",
        "LADDER_MAX_EPISODES": "max_episodes",
        "LADDER_NUM_TEST_EPISODES": "num_test_episodes",
        "LADDER_CHECKPOINT_INTERVAL": "checkpoint_interval",
        "PJE_START_STAGE": "pje_start_stage",
        "PJE_FIXED_STAGE_EPISODES": "pje_fixed_stage_episodes",
        "PJE_GATE_WINDOW": "pje_gate_window",
        "PJE_GATE_MIN_SUCCESSES": "pje_gate_min_successes",
        "PJE_GATE_MIN_DISTANCE_MEAN": "pje_gate_min_distance_mean",
        "PJE_GATE_MIN_IMPROVEMENT": "pje_gate_min_improvement",
        "PJE_GATE_PATIENCE": "pje_gate_patience",
    }
    for env_name, key in mapping.items():
        value = cfg.get(key)
        if value is not None and not os.environ.get(env_name):
            os.environ[env_name] = str(value)
    print("Webots run config: %s -> method=%s seed=%s max_episodes=%s tests=%s" % (
        cfg_path, os.environ.get("LADDER_METHOD"), os.environ.get("LADDER_SEED"),
        os.environ.get("LADDER_MAX_EPISODES"),
        os.environ.get("LADDER_NUM_TEST_EPISODES")))


_apply_webots_pilot_defaults()

from python_scripts.DQN import DQN_episoid
from python_scripts.PPO import PPO_episoid_1
from python_scripts.SAC import SAC_episoid
from python_scripts.Project_config import path_list

def main():
    # 直接指定模型路径
    #model_path = "D:/project/python_scripts/DQN/checkpoint/dqn_model_0.ckpt"
    
    #print("将使用DQN进行训练")
    #DQN_episoid.DQN_episoid()#model_path=model_path

    print("将使用PPO进行训练")
    PPO_episoid_1.PPO_episoid_1()

    #print("将使用SAC进行训练")
    #SAC_episoid.SAC_episoid()
    
if __name__ == '__main__':
    print("_________")
    with open(path_list['resetFlag'], 'r+') as file:
        file.write('1')
    main()
