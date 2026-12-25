"""Minimal, dependency-light reproducibility helpers for the CIS revision.

Environment variables (all optional):
    LADDER_SEED                training seed for random / numpy / torch (default 0)
    LADDER_ENV_SEED            seed for the Webots Supervisor's random resets (default 0)
    LADDER_NUM_TEST_EPISODES   evaluation episodes per checkpoint (default 400)
    LADDER_CHECKPOINT_INTERVAL valid training episodes between evaluations (default 200)

No behaviour is changed unless one of these variables is set, except that the
legacy default `NUM_TEST_EPISODES = 50` is restored to the protocol used by the
submitted logs (400) and that seeding is now actually performed.
"""

import json
import os
import platform
import random
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "python_scripts", "PPO", "log", "run_manifests")
MANIFEST_PATH = os.path.join(MANIFEST_DIR, "run_manifest.jsonl")


def _env_int(name, default, minimum=None):
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return int(default)
    value = int(raw)
    if minimum is not None and value < minimum:
        raise ValueError("%s=%r is below the minimum %r" % (name, value, minimum))
    return value


def get_protocol():
    """Return the evaluation/reproducibility protocol read from the environment."""
    return {
        "seed": _env_int("LADDER_SEED", 0),
        "env_seed": _env_int("LADDER_ENV_SEED", 0),
        "num_test_episodes": _env_int("LADDER_NUM_TEST_EPISODES", 400, minimum=1),
        "checkpoint_interval": _env_int("LADDER_CHECKPOINT_INTERVAL", 200, minimum=1),
    }


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch (CPU + CUDA). Returns the seed."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        # Seeding the supervised/Webots interpreter must not require torch.
        pass
    return seed


def write_manifest(protocol, extra=None):
    """Append a run-level metadata record to PPO/log/run_manifests/run_manifest.jsonl."""
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": protocol.get("seed"),
        "env_seed": protocol.get("env_seed"),
        "num_test_episodes": protocol.get("num_test_episodes"),
        "checkpoint_interval": protocol.get("checkpoint_interval"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch
        record["torch"] = torch.__version__
        record["cuda_available"] = bool(torch.cuda.is_available())
        record["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            try:
                record["gpu"] = torch.cuda.get_device_name(0)
            except Exception:
                record["gpu"] = None
    except Exception:
        pass
    if extra:
        record.update(extra)
    with open(MANIFEST_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))


def initialize_run(extra=None):
    """Read protocol, seed all local RNGs, persist metadata, and return protocol."""
    protocol = get_protocol()
    seed_everything(protocol["seed"])
    write_manifest(protocol, extra=extra)
    return protocol
