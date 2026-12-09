# RefGain

Code for **Damayanti’s Test: Diagnosing and Reducing Identity Confusion in Multi-Character Story Illustration**. RefGain is a training-free intervention that increases attention to character references during denoising.

## Repository layout

| Directory | Contents |
| --- | --- |
| `shottree/` | RefGain, backbone integrations, generation entry point, and run configuration. |
| `experiments/` | Main ViStoryBench and MultiHuman-Testbench launchers. |
| `ablations/` | Gain, onset, and reference-guidance controls. |
| `evaluation/` | Facial identity, prompt adherence, and MultiHuman-Testbench scoring. |
| `analysis/` | Attention diagnostics, error analysis, statistical summaries, and timing. |
| `scripts/` | Shared launcher utilities. |
| `patches/` | OmniGen2 patch and upstream repository revisions. |

## Setup

Use the dependency revisions in [`patches/upstream-revisions.tsv`](patches/upstream-revisions.tsv) and apply `patches/omnigen2-refgain.patch` to the pinned OmniGen2 checkout. Obtain datasets and model weights from their original releases. Set `X_P` to the workspace containing the benchmark and backbone checkouts, then use the launchers in `experiments/` or `ablations/`. The `X_PYST`, `X_PYVB`, `X_PYB`, and `X_PYQ` variables select the Python interpreters for OmniGen2, benchmark scoring, BAGEL/UNO, and Qwen-Image-Edit.

The Qwen-Image-Edit launcher uses gain 1 as the recreated Default control. Its agreement with the saved Default output was checked on one shot and was approximate.

Datasets, model weights, generated images, and run logs are kept outside the release.
