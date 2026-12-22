"""Fit and compare NumPy and scikit-learn K-Means on synthetic 2-D points."""
import argparse
import csv
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

SEED = 2026
KS = range(2, 9)
RESTARTS = 12
MAX_ITER = 100
PALETTE = ['#0072b2', '#d55e00', '#009e73', '#9451a4', '#e69f00', '#56b4e9', '#333333', '#cc79a7']


@dataclass
class Fit:
    centers: np.ndarray
    labels: np.ndarray
    inertia: float
    history: np.ndarray
    iterations: int
    converged: bool
    empty_reseeds: int


def squared_distances(x, centers):
    """Matrix of squared Euclidean distances, with points as rows."""
    return ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def lloyd(x, initial_centers, max_iter=MAX_ITER):
    """NumPy-only Lloyd iterations, retaining the initial and updated centers."""
    x = np.asarray(x, dtype=np.float64)
    centers = np.asarray(initial_centers, dtype=np.float64).copy()
    if x.ndim != 2 or centers.ndim != 2 or x.shape[1] != centers.shape[1]:
        raise ValueError('Points and centers need the same number of features.')
    k = len(centers)
    if not 1 <= k <= len(x) or max_iter < 1:
        raise ValueError('Use 1 <= k <= number of points and max_iter >= 1.')
    if not np.isfinite(x).all() or not np.isfinite(centers).all():
        raise ValueError('Points and centers must be finite.')
    history = [centers.copy()]
    last_labels = None
    converged = False
    reseeds = 0
    for iteration in range(1, max_iter + 1):
        d = squared_distances(x, centers)
        labels = d.argmin(axis=1)
        updated = centers.copy()
        empty = []
        for j in range(k):
            members = x[labels == j]
            if len(members):
                updated[j] = members.mean(axis=0)
            else:
                empty.append(j)
        # For an empty cluster, start its center at a distinct row with large
        # assignment error. This rule is not needed by the published fit.
        if empty:
            farthest = np.argsort(-d.min(axis=1), kind='stable')
            for j, idx in zip(empty, farthest):
                updated[j] = x[idx]
            reseeds += len(empty)
        history.append(updated.copy())
        stationary = np.array_equal(updated, centers)
        stable_labels = last_labels is not None and np.array_equal(labels, last_labels)
        centers, last_labels = updated, labels
        if not empty and (stationary or stable_labels):
            converged = True
            break
    final_d = squared_distances(x, centers)
    return Fit(centers, final_d.argmin(axis=1), float(final_d.min(axis=1).sum()),
               np.stack(history), iteration, converged, reseeds)


def synthetic_points():
    """Generate and shuffle 240 points; do not return generator labels."""
    rng = np.random.default_rng(SEED)
    means = [[-4.2, -2.6], [-3.2, 3.6], [2.7, -2.8], [3.0, 3.1]]
    scales = [[0.95, 0.75], [0.8, 1.1], [1.05, 0.8], [0.9, 0.85]]
    data = np.vstack([rng.normal(mean, scale, size=(60, 2))
                      for mean, scale in zip(means, scales)])
    return data[rng.permutation(len(data))]


def select_k(x):
    """For each k keep the lowest-inertia restart; then maximize silhouette."""
    rng = np.random.default_rng(SEED + 1)
    rows, candidates = [], {}
    for k in KS:
        best = None
        for _ in range(RESTARTS):
            idx = rng.choice(len(x), size=k, replace=False)
            fit = lloyd(x, x[idx])
            if fit.converged and len(np.unique(fit.labels)) == k:
                if best is None or fit.inertia < best[0].inertia - 1e-10:
                    best = (fit, idx)
        if best is None:
            raise RuntimeError(f'No converged nonempty solution for k={k}')
        fit, idx = best
        silhouette = float(silhouette_score(x, fit.labels, metric='euclidean'))
        rows.append({'k': k, 'inertia': fit.inertia, 'silhouette': silhouette})
        candidates[k] = (fit, idx)
    selected = max(rows, key=lambda r: (r['silhouette'], -r['k']))['k']
    return selected, rows, candidates[selected]


def compare(x, initial_centers, fit):
    """Compare with scikit-learn from exactly the same initial centers."""
    with threadpool_limits(limits=1):
        ref = KMeans(n_clusters=len(initial_centers), init=initial_centers.copy(),
                     n_init=1, max_iter=MAX_ITER, tol=0.0, algorithm='lloyd',
                     random_state=SEED).fit(x)
    left, right = linear_sum_assignment(squared_distances(fit.centers, ref.cluster_centers_))
    right_to_left = np.empty(len(right), dtype=int)
    right_to_left[right] = left
    point_matches = int(np.sum(fit.labels == right_to_left[ref.labels_]))
    centroid_distances = np.linalg.norm(fit.centers[left] - ref.cluster_centers_[right], axis=1)
    stats = {
        'numpy': {'inertia': fit.inertia, 'iterations': fit.iterations,
                  'empty_reseeds': fit.empty_reseeds},
        'scikit_learn': {'inertia': float(ref.inertia_), 'iterations': int(ref.n_iter_)},
        'comparison': {'ari': float(adjusted_rand_score(fit.labels, ref.labels_)),
                       'matching_labels_aligned': point_matches,
                       'max_center_distance': float(centroid_distances.max()),
                       'absolute_inertia_gap': abs(fit.inertia - float(ref.inertia_))},
    }
    return stats, right_to_left[ref.labels_]


def make_figures(out, x, fit, rows, selected):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharex=True, sharey=True, layout='constrained')
    axes[0].scatter(*x.T, s=19, color='#64748b', alpha=.72, edgecolors='none')
    axes[0].set_title('Before: unlabeled points')
    for j, (center, color) in enumerate(zip(fit.centers, PALETTE)):
        axes[1].scatter(*x[fit.labels == j].T, s=19, color=color, alpha=.75,
                        edgecolors='none', label=f'Cluster {j + 1}')
        axes[1].scatter(*center, s=120, marker='X', color=color, edgecolors='#172033', zorder=4)
    axes[1].set_title(f'After: {selected} fitted clusters (X = center)')
    fig.legend(*axes[1].get_legend_handles_labels(), loc='outside lower center',
               ncol=4, fontsize=9, frameon=False)
    for ax in axes:
        ax.set(xlabel='Feature 1', ylabel='Feature 2', aspect='equal')
        ax.grid(alpha=.16)
    fig.savefig(out / 'points_before_after.png', dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), layout='constrained',
                             gridspec_kw={'width_ratios': (1, .85)})
    ax, step_ax = axes
    ax.scatter(*x.T, s=13, color='#6b7280', alpha=.22, edgecolors='none')
    for j, (color, path) in enumerate(zip(PALETTE, fit.history.transpose(1, 0, 2))):
        ax.plot(*path.T, color=color, lw=1.8, marker='.', clip_on=False, alpha=.9)
        ax.scatter(*path[0], color='white', edgecolor=color, marker='o', linewidths=1.5, s=82, zorder=5)
        ax.scatter(*path[-1], color=color, edgecolor='#172033', marker='X', s=102, zorder=6)
        for a, b in zip(path[:-1], path[1:]):
            if np.linalg.norm(b - a) > .24:
                ax.annotate('', xy=a + (b-a)*.70, xytext=a + (b-a)*.29,
                            arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': 1.2})
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        step_ax.plot(range(1, len(steps)+1), steps, 'o-', color=color, ms=4, label=f'Center {j+1}')
    ax.set(xlabel='Feature 1', ylabel='Feature 2', aspect='equal', title='Paths: open circle → X')
    step_ax.set(xlabel='Lloyd update', ylabel='Movement (Euclidean distance)',
                xticks=range(1, fit.iterations+1), title='Distance moved per update')
    for item in axes:
        item.grid(alpha=.18)
    step_ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Centroid movement during the selected NumPy run', fontsize=14, fontweight='bold')
    fig.savefig(out / 'centroid_paths.png', dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), layout='constrained')
    for ax, metric, title, color in zip(axes, ('inertia', 'silhouette'),
            ('Elbow: within-cluster sum of squares', 'Silhouette: higher is better'), ('#176b59', '#6943a4')):
        values = [r[metric] for r in rows]
        ax.plot(list(KS), values, 'o-', color=color)
        ax.axvline(selected, color='#606b79', ls=':', label=f'Selected k = {selected}')
        ax.scatter(selected, values[list(KS).index(selected)], s=105, facecolors='none',
                   edgecolors='#172033', linewidths=1.3, zorder=4)
        ax.set(xlabel='k (number of clusters)', ylabel=metric.capitalize(), title=title, xticks=list(KS))
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / 'choose_k.png', dpi=155)
    plt.close(fig)


def run(output_dir='reproduced'):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = synthetic_points()
    selected, rows, (fit, idx) = select_k(x)
    stats, aligned = compare(x, x[idx], fit)
    result = {
        'point_count': len(x), 'seed': SEED, 'init_seed': SEED + 1,
        'k_range': list(KS), 'restarts_per_k': RESTARTS, 'max_iterations': MAX_ITER,
        'selected_k': selected, 'sweep': rows, 'initial_row_indices': idx.tolist(),
        'initial_centers': x[idx].tolist(), 'final_centers': fit.centers.tolist(),
        'centroid_history': fit.history.tolist(),
        'cluster_sizes': np.bincount(fit.labels, minlength=selected).tolist(),
        **stats,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
                        'matplotlib': matplotlib.__version__},
    }
    (out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    with (out / 'points_and_labels.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['row_index', 'feature_1', 'feature_2', 'numpy_label', 'sklearn_aligned_label'])
        writer.writerows((i, *point, a, b) for i, (point, a, b) in enumerate(zip(x, fit.labels, aligned)))
    make_figures(out, x, fit, rows, selected)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('reproduced'))
    result = run(parser.parse_args().output_dir)
    print(' k      inertia  silhouette')
    for row in result['sweep']:
        print(f"{row['k']:2d}  {row['inertia']:11.4f}  {row['silhouette']:10.4f}")
    print('Selected k:', result['selected_k'])
    for name in ('numpy', 'scikit_learn', 'comparison'):
        print(f'{name}: {result[name]}')
