"""Render comparable learning curves and held-out confusion matrices."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = {'cnn': 'Scratch CNN', 'efficientnet': 'EfficientNet-B0 (frozen backbone)'}
COLORS = {'cnn': '#176b59', 'efficientnet': '#6943a4'}


def render(folder):
    folder = Path(folder)
    records = {name: json.loads((folder / f'{name}.json').read_text()) for name in LABELS}
    classes = json.loads((folder / 'split.json').read_text())['classes']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, metric, title in zip(axes, ('accuracy', 'loss'), ('Accuracy (%)', 'Cross-entropy loss')):
        for name, result in records.items():
            epochs = [row['epoch'] for row in result['history']]
            for split, style in (('train', '--'), ('val', '-')):
                values = [row[split][metric] * (100 if metric == 'accuracy' else 1)
                          for row in result['history']]
                ax.plot(epochs, values, style, color=COLORS[name], marker='.',
                        label=f'{LABELS[name]} / {split}')
        ax.set(xlabel='Epoch', ylabel=title, xticks=epochs)
        ax.grid(axis='y', alpha=0.2)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle('Fashion-MNIST learning curves', fontsize=15, fontweight='bold')
    fig.savefig(folder / 'learning_curves.png', dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
    vmax = max(int(np.array(r['confusion']).max()) for r in records.values())
    for ax, (name, result) in zip(axes, records.items()):
        matrix = np.asarray(result['confusion'])
        image = ax.imshow(matrix, vmin=0, vmax=vmax, cmap='Blues')
        ax.set_title(f'{LABELS[name]}\n{result["test"]["accuracy"]:.2%} test accuracy', fontsize=11)
        ax.set_xticks(range(len(classes)), classes, rotation=42, ha='right')
        ax.set_yticks(range(len(classes)), classes)
        ax.set(xlabel='Predicted class', ylabel='True class')
        ax.tick_params(length=0, labelsize=8)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=8,
                    color='white' if matrix[i, j] >= vmax * 0.53 else '#14273d')
    fig.colorbar(image, ax=axes, label='Number of images', shrink=0.78)
    fig.suptitle('Held-out test confusion matrices', fontsize=15, fontweight='bold')
    fig.savefig(folder / 'confusion_matrices.png', dpi=145)
    plt.close(fig)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced')
    render(parser.parse_args().output_dir)
