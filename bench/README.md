# What happens when two objects cross?

I held the detections fixed and changed one setting, whether the tracker could use a synthetic appearance descriptor alongside motion. Both strategies received identical detections with the ground-truth IDs removed.

[Explore the comparison](https://lyftium.github.io/case-tracking.html#identity) · [All 44 paired sequences](../results/paired_tracking.json)

## Forty additional sequences

Each of four scene configurations gets ten seed offsets from 100,000 to 1,000,000 in increments of 100,000. Each sequence lasts 120 frames. The four original seeds are reported separately.

| TrackEval metric | Motion | Motion + appearance |
|---|---:|---:|
| Identity switches, sum | 138 | 69 |
| IDF1, mean | 86.47% | 90.96% |
| HOTA, mean | 66.30% | 68.87% |
| Association accuracy, mean | 64.56% | 68.05% |
| Detection accuracy, mean | 68.15% | 69.73% |

TrackEval reports fewer switches in 30 sequences, a tie in six and more switches in four. Seed 100042 is a counterexample. Switches increase from one to three, while IDF1 falls from 91.33% to 85.61%.

The local scorer gives 154 and 78 switches on the same additional scenes. [TrackEval CLEAR](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/clear.py#L78-L96) prioritizes continuing previous matches at valid overlap. The [local assignment](../src/edge_uav_tracker/metrics.py) uses overlap alone. Both see the same pairwise IoUs. Identity and CLEAR use 0.50. [HOTA](https://arxiv.org/abs/2009.07736) uses its standard threshold grid. Means give each sequence equal weight.

## Reproduce

Use Python 3.11 and a separate virtual environment at the repository root. TrackEval is optional and used only for this offline evaluation.

```bash
python -m pip install -e . numpy scipy
git clone https://github.com/JonathonLuiten/TrackEval.git ../TrackEval
git -C ../TrackEval checkout --detach 12c8791b303e0a0b50f753af204249e622d0281a
PYTHONPATH=../TrackEval python bench/paired_tracking.py --output paired.json
```

The receipt records library versions. The script restores the legacy NumPy scalar names used by that TrackEval revision in the benchmark process. The optional BURST dataset package is unused.

The generator supplies appearance vectors, not embeddings extracted from a video. This measures sensitivity to seeds within one simulator. The air show video on the portfolio is a separate visual demonstration. None of these numbers establish real-world accuracy or onboard latency.
