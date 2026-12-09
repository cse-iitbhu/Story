"""Load run definitions (configs/runs.yaml) into TopologyConfig objects."""
from __future__ import annotations

import copy
import os
from typing import List

import yaml

from .graph import EdgeWeights, TopologyConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_YAML = os.path.join(ROOT, "configs", "runs.yaml")


def load_yaml(path: str = RUNS_YAML) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def topology(backbone: str, mode: str, seed: int = 0, path: str = RUNS_YAML) -> TopologyConfig:
    cfg = load_yaml(path)
    spec = copy.deepcopy(cfg["defaults"])
    over = cfg[backbone][mode] or {}
    for k, v in over.items():
        if k == "weights":
            spec["weights"] = {**spec["weights"], **v}
        else:
            spec[k] = v
    w = EdgeWeights(**spec.pop("weights"))
    return TopologyConfig(weights=w, seed=seed, **spec)


def split_ids(name: str, all_ids: List[str], path: str = RUNS_YAML) -> List[str]:
    cfg = load_yaml(path)
    if name == "full":
        return list(all_ids)
    if name == "full_minus_dev":
        dev = set(cfg["splits"]["dev"])
        return [s for s in all_ids if s not in dev]
    return list(cfg["splits"][name])
