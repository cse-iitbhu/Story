"""Compute a ViStoryBench adaptation of UMO ID-Conf from saved OmniGen2 renders."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np


RUNS = ("full_plain", "full_ig4", "full_uni")
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
LITE_AND_DEV = set(
    "01 08 09 15 17 19 24 27 28 29 32 41 52 53 55 57 60 64 68 79 02 03 04 05 06".split()
)


def collect_shots(dataset):
    for path in sorted(dataset.glob("*/story.json")):
        story = path.parent.name
        if story in LITE_AND_DEV:
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        realistic = {
            name for name, info in data["Characters"].items()
            if info.get("tag") == "realistic_human"
        }
        for shot in data["Shots"]:
            cast = shot["Characters Appearing"].get("en", [])
            eligible = [name for name in dict.fromkeys(cast) if name in realistic]
            if len(eligible) >= 2:
                yield story, int(shot["index"]), eligible


def score_image(references, faces):
    if len(faces) < 2:
        return None, "fewer_than_two_faces"
    sims = references @ np.asarray(faces).T
    top_two = np.sort(sims, axis=1)[:, -2:]
    if np.any(top_two[:, 1] <= 0):
        return None, "nonpositive_best_similarity"
    margins = 1 - np.clip(top_two[:, 0] / top_two[:, 1], 0, 1)
    return float(margins.mean()), ""


def story_bootstrap(rows):
    if not rows:
        return {}
    stories, inverse = np.unique([row["story"] for row in rows], return_inverse=True)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(42)
    samples = rng.integers(len(stories), size=(5000, len(stories)))
    draws_n = counts[samples].sum(axis=1)
    result = {
        "paired_shots": len(rows),
        "paired_stories": len(stories),
        "mean_by_run": {run: float(np.mean([row[run] for row in rows])) for run in RUNS},
    }
    for baseline in RUNS[:2]:
        delta = np.asarray([row["full_uni"] - row[baseline] for row in rows])
        sums = np.bincount(inverse, weights=delta)
        boot = sums[samples].sum(axis=1) / draws_n
        result[f"RefGain_minus_{baseline}"] = {
            "mean": float(delta.mean()),
            "story_bootstrap_95pct": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(f"{_PROJECT}"))
    parser.add_argument("--limit", type=int, default=0, help="Evenly spaced pilot shots; 0 means all")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    data = args.project / "vistorybench/data"
    dataset = data / "dataset/ViStory"
    renders = data / "outputs/omnigen2/parallel/en"
    weights = data / "pretrain/insightface"
    shots = list(collect_shots(dataset))
    if not shots or any(not (renders / run).is_dir() for run in RUNS):
        parser.error("could not find the held-out dataset and all three render directories")
    if not list((weights / "models/antelopev2").glob("*.onnx")):
        parser.error(f"antelopev2 files are missing under {weights}")
    total = len(shots)
    if 0 < args.limit < total:
        shots = [shots[i] for i in np.linspace(0, total - 1, args.limit, dtype=int)]
    args.out.mkdir(parents=True, exist_ok=False)

    import cv2
    from insightface.app import FaceAnalysis

    start = time.monotonic()
    cv2.setNumThreads(1)
    app = FaceAnalysis(
        name="antelopev2", root=str(weights),
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(320, 320))

    def detect(path):
        image = cv2.imread(str(path))
        return None if image is None else app.get(image)

    references = {}
    counts = Counter()
    paired = []
    fields = ["story", "shot", "cast", "reference_count"]
    for run in RUNS:
        fields.extend((run, f"{run}_faces", f"{run}_status"))
    with (args.out / "scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (story, shot, cast) in enumerate(shots, 1):
            row = {"story": story, "shot": shot, "cast": "|".join(cast)}
            ref_vectors = []
            for name in cast:
                key = (story, name)
                if key not in references:
                    vectors = []
                    folder = dataset / story / "image" / name
                    for image in sorted(folder.glob("*")):
                        if image.suffix.lower() not in IMAGE_TYPES:
                            continue
                        faces = detect(image)
                        if faces:
                            face = max(faces, key=lambda f: np.prod(f.bbox[2:] - f.bbox[:2]))
                            vectors.append(face.normed_embedding)
                    centroid = np.mean(vectors, axis=0) if vectors else None
                    length = np.linalg.norm(centroid) if centroid is not None else 0
                    references[key] = centroid / length if length > 0 else None
                if references[key] is not None:
                    ref_vectors.append(references[key])
            row["reference_count"] = len(ref_vectors)
            for run in RUNS:
                if len(ref_vectors) < len(cast):
                    score, number, status = None, None, "missing_reference_face"
                else:
                    faces = detect(renders / run / story / f"shot_{shot:02d}.png")
                    if faces is None:
                        score, number, status = None, None, "missing_or_unreadable_render"
                    else:
                        number = len(faces)
                        score, status = score_image(
                            np.asarray(ref_vectors), [face.normed_embedding for face in faces],
                        )
                row.update({run: score, f"{run}_faces": number, f"{run}_status": status})
                counts[f"{run}:{status or 'scored'}"] += 1
            if all(row[run] is not None for run in RUNS):
                paired.append(row)
            writer.writerow(row)
            if index % 20 == 0 or index == len(shots):
                stream.flush()
                print(f"{index}/{len(shots)} shots, {len(paired)} paired", flush=True)

    elapsed = time.monotonic() - start
    summary = {
        "eligible_heldout_shots": total,
        "attempted_shots": len(shots),
        "seconds": round(elapsed, 2),
        "projected_full_minutes_from_this_run": round(elapsed * total / len(shots) / 60, 1),
        "status_counts": counts,
        "paired_coverage": len(paired) / len(shots),
        **story_bootstrap(paired),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
