"""Run MultiHuman-Testbench's compute_scores.py unchanged. Only gather_and_print_scores is replaced by an exact copy of
utils/util.py lines 181-208 with the missing `continue` after "Not enough samples" (their loop otherwise divides by zero).
Usage (from the repo root, PYTHONPATH=.): python score_mht.py --stored_result_path=DIR"""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_PROJECT = _release_os.environ.get("X_P", str(_RELEASE_ROOT))

import runpy, sys
sys.path.insert(0, f"{_PROJECT}/MultiHuman-Testbench")
import utils, utils.util as U
def gather_and_print_scores(accuracy, face_sim, hps, split_metrics, total, total_people):
    accuracy /= total; face_sim /= total; hps /= total
    print(f"Count Accuracy: {accuracy}, Face Similarity: {face_sim}, HPS: {hps}")
    for num_people in range(1, 6):
        if total_people[num_people] == 0:
            print(f"Not enough samples for {num_people} people."); continue
        print(f"People={num_people} Count Accuracy: {split_metrics[num_people][2]/(total_people[num_people])}, "
              f"Face Similarity: {split_metrics[num_people][1]/(total_people[num_people])}, "
              f"HPS: {split_metrics[num_people][0]/(total_people[num_people])}")
U.gather_and_print_scores = gather_and_print_scores; utils.gather_and_print_scores = gather_and_print_scores
sys.argv = ["compute_scores.py"] + sys.argv[1:]
runpy.run_path(f"{_PROJECT}/MultiHuman-Testbench/benchmarking/compute_scores.py", run_name="__main__")
