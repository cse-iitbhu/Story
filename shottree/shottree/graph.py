"""Generation topologies for story visualization.

A story is a list of shots. A *topology* assigns every shot a (possibly empty)
list of parent shots whose generated images are fed to the generator as extra
visual context, in addition to the character reference images. Shots are
generated level by level: a shot's level is 1 + the max level of its parents,
and all shots of a level can be generated in parallel.

    parallel : no parents                              (1 level;  ViStoryBench protocol)
    chain    : parent = previous shot in story order   (N levels; classic autoregressive)
    star     : parent = one anchor shot                (2 levels)
    random   : random recursive tree, depth-capped     (control for depth)
    tree     : ShotTree, maximum spanning tree of the shot-similarity graph,
               rooted at the most central shot, depth-capped (ours)
    tree2    : ShotTree + a second parent (a DAG)
    forest   : ShotTree with a link gate: a shot whose best available parent is
               weaker than `min_link_weight` gets no parent (starts a new tree)

Adapted baselines from related work (same generator, same image budget; these are
adaptations of the scheduling rule only, not reproductions of the full systems):
    retrieve : most similar earlier shot in story order (Adaptive Visual Conditioning-style)
    recent   : most recent earlier shot with a shared character and setting
               (CustFilmer-style script-annotation memory, mu = 1)
    dag      : dependency DAG; up to `max_parents` earlier shots with weight
               >= `link_threshold`, generated in topological order (ViMax-style)
    entity   : entity-first scheduling; for each character, a "source" shot (fewest
               characters, then earliest) is generated first and becomes the reference
               for that character's other shots (GroundShot-style)
    elect    : draft-then-elect; anchors per character are the best shots of the
               parallel run, and every shot is re-generated with its characters'
               anchors (ELECT-style). Parents point to *draft* images (Plan.external).

Everything here is pure Python/numpy and uses only the benchmark's own shot
metadata (on-stage characters, setting description, order), no LLM.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .textsim import tfidf_cosine

TOPOLOGIES = ("parallel", "chain", "star", "random", "tree", "tree2", "forest",
              "retrieve", "recent", "dag", "entity", "elect")


@dataclass
class Shot:
    index: int
    characters: List[str]
    scene: str = ""
    camera: str = ""


@dataclass
class EdgeWeights:
    characters: float = 1.0   # Jaccard overlap of on-stage characters
    scene: float = 1.0        # TF-IDF cosine of the setting descriptions
    time: float = 0.5         # exp(-|i-j| / time_scale)
    time_scale: float = 3.0


@dataclass
class TopologyConfig:
    kind: str = "tree"
    max_depth: Optional[int] = 2          # None = unlimited (plain maximum spanning tree)
    root: str = "central"                 # central | first
    weights: EdgeWeights = field(default_factory=EdgeWeights)
    second_parent_min_weight: float = 0.5  # tree2: add a 2nd parent only if similar enough
    min_link_weight: Optional[float] = None  # forest: link gate (None = always link)
    link_threshold: float = 1.0            # dag: minimum edge weight for a dependency
    max_parents: int = 2                   # dag / entity / elect: generated-image budget per shot
    scene_match: float = 0.5               # recent / entity: TF-IDF cosine for "same setting"
    anchors: Optional[Dict[str, int]] = None  # elect: character -> draft shot index
    char_subset: bool = False              # tree: a parent may only show characters the child also has
    char_equal: bool = False               # tree: a parent must show exactly the child's characters
    seed: int = 0


@dataclass
class Plan:
    parents: Dict[int, List[int]]        # shot -> parent shots
    depth: Dict[int, int]                # tree depth (0 = no parents)
    levels: List[List[int]]              # generation waves; shots in a wave are independent
    weights: Optional[np.ndarray] = None
    external: Dict[int, List[int]] = field(default_factory=dict)  # elect: draft shots used as inputs
    pre_levels: int = 0                  # waves that must run before this plan (elect: the draft run)

    @property
    def n_levels(self) -> int:
        return len(self.levels) + self.pre_levels

    def to_json(self) -> dict:
        return {"parents": {str(k): v for k, v in self.parents.items()},
                "depth": {str(k): v for k, v in self.depth.items()},
                "levels": self.levels,
                "external": {str(k): v for k, v in self.external.items()},
                "pre_levels": self.pre_levels}


# ----------------------------------------------------------------------------
# similarity graph
# ----------------------------------------------------------------------------

def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def similarity_matrix(shots: List[Shot], w: EdgeWeights) -> np.ndarray:
    n = len(shots)
    S = np.zeros((n, n))
    scene = tfidf_cosine([s.scene for s in shots]) if w.scene else np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            S[i, j] = (w.characters * jaccard(shots[i].characters, shots[j].characters)
                       + w.scene * scene[i, j]
                       + w.time * math.exp(-abs(i - j) / w.time_scale))
    return S


# ----------------------------------------------------------------------------
# topologies
# ----------------------------------------------------------------------------

def _levels_from_parents(n: int, parents: Dict[int, List[int]]) -> (Dict[int, int], List[List[int]]):
    depth: Dict[int, int] = {}

    def d(i, stack=()):
        if i in depth:
            return depth[i]
        if i in stack:
            raise ValueError("cycle in parent graph")
        ps = parents.get(i, [])
        depth[i] = 0 if not ps else 1 + max(d(p, stack + (i,)) for p in ps)
        return depth[i]

    for i in range(n):
        d(i)
    L = max(depth.values()) + 1 if depth else 0
    levels = [[i for i in range(n) if depth[i] == l] for l in range(L)]
    return depth, levels


def choose_root(S: np.ndarray, how: str) -> int:
    if how == "first" or S.shape[0] == 1:
        return 0
    if how == "central":
        return int(np.argmax(S.sum(1)))  # ties -> earliest shot
    raise ValueError(how)


def equal_allowed(shots: List[Shot]) -> np.ndarray:
    """allowed[u, v] = parent u has exactly the same on-stage characters as child v."""
    n = len(shots)
    A = np.zeros((n, n), dtype=bool)
    for u in range(n):
        for v in range(n):
            A[u, v] = u != v and set(shots[u].characters) == set(shots[v].characters)
    return A


def subset_allowed(shots: List[Shot]) -> np.ndarray:
    """allowed[u, v] = parent u may be shown to child v: every character on stage in u is also in v.
    A shot without characters can therefore only take a parent without characters."""
    n = len(shots)
    A = np.zeros((n, n), dtype=bool)
    for u in range(n):
        cu = set(shots[u].characters)
        for v in range(n):
            A[u, v] = u != v and cu <= set(shots[v].characters)
    return A


def capped_max_spanning_tree(S: np.ndarray, root: int, max_depth: Optional[int],
                             min_link_weight: Optional[float] = None,
                             allowed: Optional[np.ndarray] = None) -> Dict[int, List[int]]:
    """Greedy Prim-style growth on similarities, restricted to parents of depth < max_depth.

    Without a depth cap this is Prim's maximum spanning tree. With a cap it is a
    depth-constrained greedy heuristic (no optimality claim). With `min_link_weight`,
    a shot whose best attachable parent is weaker than the gate starts a new tree
    (depth 0); the most central remaining shot is chosen as that new root.
    """
    n = S.shape[0]
    in_tree = {root}
    depth = {root: 0}
    parents: Dict[int, List[int]] = {root: []}
    central = S.sum(1)
    while len(in_tree) < n:
        best = None
        for u in in_tree:
            if max_depth is not None and depth[u] >= max_depth:
                continue
            for v in range(n):
                if v in in_tree or (allowed is not None and not allowed[u, v]):
                    continue
                key = (S[u, v], -abs(u - v), -v)  # ties: closer in time, then earlier
                if best is None or key > best[0]:
                    best = (key, u, v)
        if best is None or (min_link_weight is not None and best[0][0] < min_link_weight):
            rest = [v for v in range(n) if v not in in_tree]
            v = max(rest, key=lambda x: (central[x], -x))
            in_tree.add(v)
            depth[v], parents[v] = 0, []
            continue
        _, u, v = best
        in_tree.add(v)
        depth[v] = depth[u] + 1
        parents[v] = [u]
    return parents


def random_tree(n: int, root: int, max_depth: Optional[int], seed: int) -> Dict[int, List[int]]:
    rng = random.Random(seed)
    order = [i for i in range(n) if i != root]
    rng.shuffle(order)
    parents, depth = {root: []}, {root: 0}
    for v in order:
        cands = [u for u in depth if max_depth is None or depth[u] < max_depth]
        u = rng.choice(cands)
        parents[v], depth[v] = [u], depth[u] + 1
    return parents


def add_second_parents(parents: Dict[int, List[int]], S: np.ndarray, min_w: float) -> Dict[int, List[int]]:
    depth, _ = _levels_from_parents(S.shape[0], parents)
    out = {k: list(v) for k, v in parents.items()}
    for v, ps in parents.items():
        if not ps:
            continue
        # any shot generated strictly earlier (shallower) that is not already a parent
        cands = [u for u in range(S.shape[0]) if depth[u] < depth[v] and u not in ps]
        if not cands:
            continue
        u = max(cands, key=lambda c: (S[c, v], -abs(c - v)))
        if S[u, v] >= min_w:
            out[v].append(u)
    return out


def retrieve_parents(S: np.ndarray) -> Dict[int, List[int]]:
    """Story order; parent = most similar earlier shot (ties -> most recent)."""
    n = S.shape[0]
    return {i: ([max(range(i), key=lambda j: (S[j, i], j))] if i > 0 else []) for i in range(n)}


def recent_parents(shots: List[Shot], scene: np.ndarray, scene_match: float) -> Dict[int, List[int]]:
    """Story order; parent = most recent earlier shot sharing a character and the setting,
    else the most recent sharing a character, else none."""
    out: Dict[int, List[int]] = {}
    for i, s in enumerate(shots):
        ci = set(s.characters)
        both = [j for j in range(i) if ci & set(shots[j].characters) and scene[i, j] >= scene_match]
        char = [j for j in range(i) if ci & set(shots[j].characters)]
        out[i] = [max(both)] if both else ([max(char)] if char else [])
    return out


def dag_parents(S: np.ndarray, threshold: float, k: int) -> Dict[int, List[int]]:
    """Story order; parents = the k most similar earlier shots whose weight is above threshold."""
    n = S.shape[0]
    out: Dict[int, List[int]] = {}
    for i in range(n):
        c = sorted((j for j in range(i) if S[j, i] >= threshold), key=lambda j: (-S[j, i], -j))
        out[i] = sorted(c[:k])
    return out


def entity_parents(shots: List[Shot], scene: np.ndarray, scene_match: float, k: int) -> Dict[int, List[int]]:
    """Entity-first: one source shot per character (fewest on-stage characters, then earliest).
    Sources are generated first without parents; every other shot takes the sources of its
    characters (in script order, at most k). A shot without characters takes the most
    similar source by setting if it is similar enough."""
    source: Dict[str, int] = {}
    for c in dict.fromkeys(c for s in shots for c in s.characters):
        cands = [s.index for s in shots if c in s.characters]
        source[c] = min(cands, key=lambda i: (len(set(shots[i].characters)), i))
    srcs = sorted(set(source.values()))
    out: Dict[int, List[int]] = {}
    for i, s in enumerate(shots):
        if i in srcs:
            out[i] = []
            continue
        ps = list(dict.fromkeys(source[c] for c in s.characters if c in source))[:k]
        if not ps and srcs:
            j = max(srcs, key=lambda u: (scene[i, u], -abs(u - i)))
            ps = [j] if scene[i, j] >= scene_match else []
        out[i] = ps
    return out


def elect_external(shots: List[Shot], anchors: Dict[str, int], k: int) -> Dict[int, List[int]]:
    """Draft shot indices (from the parallel run) given to each shot: its characters' anchors."""
    return {s.index: list(dict.fromkeys(anchors[c] for c in s.characters if c in anchors))[:k] for s in shots}


def plan(shots: List[Shot], cfg: TopologyConfig) -> Plan:
    n = len(shots)
    if n == 0:
        return Plan({}, {}, [])
    S = None
    external: Dict[int, List[int]] = {}
    pre = 0
    if cfg.kind == "parallel":
        parents = {i: [] for i in range(n)}
    elif cfg.kind == "chain":
        parents = {i: ([i - 1] if i > 0 else []) for i in range(n)}
    elif cfg.kind == "elect":
        if cfg.anchors is None:
            raise ValueError("elect needs anchors (scripts/elect_anchors.py)")
        parents = {i: [] for i in range(n)}
        external = elect_external(shots, cfg.anchors, cfg.max_parents)
        pre = 1
    else:
        S = similarity_matrix(shots, cfg.weights)
        scene = tfidf_cosine([s.scene for s in shots])
        root = choose_root(S, cfg.root)
        if cfg.kind == "star":
            parents = {i: ([] if i == root else [root]) for i in range(n)}
        elif cfg.kind == "random":
            parents = random_tree(n, root, cfg.max_depth, cfg.seed)
        elif cfg.kind in ("tree", "tree2", "forest"):
            gate = cfg.min_link_weight if cfg.kind == "forest" else None
            allowed = (equal_allowed(shots) if cfg.char_equal else
                       subset_allowed(shots) if cfg.char_subset else None)
            if allowed is not None and shots[root].characters == [] and any(s.characters for s in shots):
                root = max(range(n), key=lambda i: (len(set(shots[i].characters)), S[i].sum(), -i))
            parents = capped_max_spanning_tree(S, root, cfg.max_depth, gate, allowed)
            if cfg.kind == "tree2":
                parents = add_second_parents(parents, S, cfg.second_parent_min_weight)
        elif cfg.kind == "retrieve":
            parents = retrieve_parents(S)
        elif cfg.kind == "recent":
            parents = recent_parents(shots, scene, cfg.scene_match)
        elif cfg.kind == "dag":
            parents = dag_parents(S, cfg.link_threshold, cfg.max_parents)
        elif cfg.kind == "entity":
            parents = entity_parents(shots, scene, cfg.scene_match, cfg.max_parents)
        else:
            raise ValueError(f"unknown topology {cfg.kind!r}")
    depth, levels = _levels_from_parents(n, parents)
    return Plan(parents, depth, levels, S, external, pre)


# ----------------------------------------------------------------------------
# cost model
# ----------------------------------------------------------------------------

def ideal_latency(levels: List[List[int]], seconds: Dict[int, float], workers: int) -> float:
    """Wall-clock if each level runs on `workers` parallel generators (list scheduling)."""
    total = 0.0
    for lvl in levels:
        loads = [0.0] * max(1, workers)
        for s in sorted(lvl, key=lambda i: -seconds.get(i, 0.0)):
            k = int(np.argmin(loads))
            loads[k] += seconds.get(s, 0.0)
        total += max(loads)
    return total
