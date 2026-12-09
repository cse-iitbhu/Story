"""Load generation settings and story splits."""
from __future__ import annotations

import os
from typing import List

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_YAML = os.path.join(ROOT, "configs", "runs.yaml")


def load_yaml(path: str = RUNS_YAML) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_ids(name: str, all_ids: List[str], path: str = RUNS_YAML) -> List[str]:
    cfg = load_yaml(path)
    if name == "full":
        return list(all_ids)
    if name == "full_minus_dev":
        dev = set(cfg["splits"]["dev"])
        return [s for s in all_ids if s not in dev]
    return list(cfg["splits"][name])
