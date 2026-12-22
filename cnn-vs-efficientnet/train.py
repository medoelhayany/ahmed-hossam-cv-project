"""Train CNN and EfficientNet-B0 on a fixed Fashion-MNIST CPU benchmark."""
import argparse
import copy
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parent
CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal',
           'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
SEED = 2026
BATCH = 64
EPOCHS = 8
SIDE = 64
LR = 0.001
COUNTS = {'train': 1000, 'val': 200, 'test': 500}  # Each count is per class.
PILOT_TEST_PER_CLASS = 200  # Excluded from the final held-out benchmark.

WEIGHTS = models.EfficientNet_B0_Weights.IMAGENET1K_V1
MODELS = ('cnn', 'efficientnet')


class FashionMNIST(datasets.FashionMNIST):
    # Official dataset repository, over HTTPS. Torchvision checks the archives.
    mirrors = ['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']


class ScratchCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(64 * 3 * 3, 10),
        )


def make_data(data_dir):
    p = WEIGHTS.transforms()
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((SIDE, SIDE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(p.mean, p.std),
    ])
    original_train = FashionMNIST(data_dir, train=True, download=True, transform=transform)
    original_test = FashionMNIST(data_dir, train=False, download=False, transform=transform)
    rng = np.random.default_rng(SEED)
    indices = {key: [] for key in COUNTS}
    for c in range(len(CLASSES)):
        order = rng.permutation(np.flatnonzero(original_train.targets.numpy() == c))
        indices['train'].extend(order[:COUNTS['train']].tolist())
        indices['val'].extend(order[COUNTS['train']:COUNTS['train'] + COUNTS['val']].tolist())
        order_test = rng.permutation(np.flatnonzero(original_test.targets.numpy() == c))
        indices['test'].extend(order_test[PILOT_TEST_PER_CLASS:PILOT_TEST_PER_CLASS + COUNTS['test']].tolist())
    assert not set(indices['train']) & set(indices['val'])
    for split in indices:
        indices[split] = rng.permutation(indices[split]).tolist()
        assert len(set(indices[split])) == COUNTS[split] * len(CLASSES)
    data = {key: Subset(original_test if key == 'test' else original_train, ids)
            for key, ids in indices.items()}
    return data, indices


def loader(dataset, shuffle=False):
    return DataLoader(dataset, batch_size=BATCH, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(SEED))


@torch.inference_mode()
def features(backbone, dataset):
    batches, labels = [], []
    for x, y in loader(dataset):
        batches.append(backbone(x))
        labels.append(y)
    # Inference-mode tensors cannot be saved for backward by the linear head.
    return torch.cat(batches), torch.cat(labels)


def epoch(model, batches, optimizer=None, predictions=False):
    model.train(optimizer is not None)
    correct, count, total_loss = 0, 0, 0.0
    truth, guess = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in batches:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            pred = logits.argmax(1)
            n = len(y)
            total_loss += loss.item() * n
            count += n
            correct += int((pred == y).sum())
            if predictions:
                truth.extend(y.tolist())
                guess.extend(pred.tolist())
    result = {'accuracy': correct / count, 'loss': total_loss / count}
    return (result, truth, guess) if predictions else result


def run_model(name, data, indices, output_dir):
    torch.manual_seed(SEED)
    backbone = None
    if name == 'cnn':
        model = ScratchCNN()
    else:
        pretrained = models.efficientnet_b0(weights=WEIGHTS)
        backbone = nn.Sequential(pretrained.features, pretrained.avgpool, nn.Flatten())
        backbone.requires_grad_(False).eval()  # Freeze BatchNorm as well as weights.
        model = nn.Linear(pretrained.classifier[-1].in_features, len(CLASSES))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in backbone.parameters()) if backbone is not None else 0
    start = time.perf_counter()
    fit = {key: data[key] for key in ('train', 'val')}
    if backbone is not None:
        for key in fit:
            x, y = features(backbone, fit[key])
            fit[key] = TensorDataset(x.clone(), y.clone())
    feature_seconds = time.perf_counter() - start if backbone is not None else 0.0
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    train_batches, val_batches = loader(fit['train'], shuffle=True), loader(fit['val'])
    history = []
    best_loss = float('inf')
    for i in range(1, EPOCHS + 1):
        tr = epoch(model, train_batches, optim)
        va = epoch(model, val_batches)
        history.append({'epoch': i, 'train': tr, 'val': va})
        if va['loss'] < best_loss:
            best_loss, best_i, best_state = va['loss'], i, copy.deepcopy(model.state_dict())
        print(f'{name:12s} {i:2d}/{EPOCHS}: train acc {tr["accuracy"]:.4f}, '
              f'val acc {va["accuracy"]:.4f}, val loss {va["loss"]:.4f}', flush=True)
    fit_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    full_model = model if backbone is None else nn.Sequential(backbone, model)
    test, truth, pred = epoch(full_model, loader(data['test']), predictions=True)
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (truth, pred), 1)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), denominator, where=denominator > 0,
                   out=np.zeros(len(CLASSES), dtype=float))
    test['macro_f1'] = float(f1.mean())
    result = dict(model=name, best_epoch=best_i, params_total=trainable + frozen,
                  params_trainable=trainable, fit_seconds=fit_seconds,
                  feature_seconds=feature_seconds, history=history, test=test,
                  confusion=confusion.tolist())
    (output_dir / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output_dir / f'{name}_test_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['official_test_index', 'true_label', 'predicted_label'])
        writer.writerows(zip(indices['test'], truth, pred))
    print(f'{name}: {test}, best epoch {best_i}, fit {fit_seconds:.2f}s', flush=True)
    return result


def run(data_dir=ROOT / 'data', output_dir=ROOT / 'reproduced', selected=MODELS):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data, indices = make_data(Path(data_dir))
    manifest = dict(seed=SEED, classes=CLASSES, indices=indices,
                    sources={'train': 'official train', 'val': 'official train',
                             'test': 'official test'})
    (output_dir / 'split.json').write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
    metadata = dict(epochs=EPOCHS, image_side=SIDE, batch_size=BATCH, learning_rate=LR,
                    torch=torch.__version__, torchvision=torchvision.__version__,
                    python=platform.python_version(), platform=platform.machine(),
                    device='cpu', torch_threads=torch.get_num_threads(),
                    weights=WEIGHTS.name, counts={k: len(v) for k, v in data.items()})
    (output_dir / 'run_config.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return {name: run_model(name, data, indices, output_dir) for name in selected}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced')
    parser.add_argument('--model', choices=('both', *MODELS), default='both')
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, MODELS if args.model == 'both' else (args.model,))
