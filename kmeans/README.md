# K-Means on synthetic 2D points

This exercise generates 240 two-dimensional Gaussian points with a fixed seed and shuffles their order. The clustering code never sees the generator's group labels. Both features use comparable units, so we use Euclidean distances without scaling.

## Method and results

The NumPy implementation alternates between assigning points to their nearest center and replacing each center with the mean of its assigned points. It saves center positions after each update and stops when assignments or centers stop changing, or at 100 iterations. An empty cluster is reseeded at a point with high assignment error; this was not needed in the selected run.

For each `k` from 2 to 8, the script tries 12 random initializations and keeps the converged fit with the lowest inertia (within-cluster sum of squared distances). It selects `k` by the highest mean silhouette score, with the elbow curve as a cross-check. The winning value was **k = 4** (silhouette **0.7060**). Inertia dropped from 1,454.5926 at `k = 3` to 428.9602 at `k = 4`, then only to 360.1044 at `k = 5`.

| Same input and initial centers | NumPy from scratch | scikit-learn |
|---|---:|---:|
| Inertia | 428.960227 | 428.960227 |
| Lloyd iterations | 3 | 3 |

The two fits agreed on all **240 of 240** point assignments after matching cluster IDs (adjusted Rand index **1.000**). The largest matched center distance was **2.84 × 10⁻¹⁵**, consistent with floating-point rounding. Both runs used the same initial rows, Lloyd updates and 100-iteration cap. This is a check on this dataset, not a guarantee of agreement for degenerate inputs or of good performance on non-compact clusters.

![Unlabeled points and fitted clusters](points_before_after.png)

![Centroid paths and distances moved per update](centroid_paths.png)

![Inertia elbow and silhouette score over tested values of k](choose_k.png)

## Reproduce

From this folder, use Python 3.10:

```bash
python -m pip install -r requirements.txt
python kmeans_demo.py
```

Or open [kmeans_demo.ipynb](kmeans_demo.ipynb) in Jupyter and Run All. Both write new outputs to `reproduced/`. The published `metrics.json` has the full k sweep, initial points, final centers and center history. `points_and_labels.csv` contains all generated coordinates and both assignments after ID alignment. No external dataset is needed.
