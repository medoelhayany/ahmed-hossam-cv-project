# Fashion-MNIST: Scratch CNN vs. EfficientNet-B0

This is a separate computer-vision exercise. It compares a randomly initialized CNN with ImageNet transfer learning on ten clothing classes. Fashion-MNIST is a small download with balanced classes and an official test set, so the experiment can run on one CPU core without a GPU.

## Data and evaluation

| Split | Images | Per class | Source |
|---|---:|---:|---|
| Train | 10,000 | 1,000 | Official training set |
| Validation | 2,000 | 200 | Official training set, separate from training |
| Test | 5,000 | 500 | Official test set, excluding the 2,000 images used in a pilot run |

Seed `2026` fixes the stratified selection and shuffling. Both models use the same image indices, preprocessing (grayscale copied into three channels, resized to 64 × 64, then ImageNet normalization), batch size 64, Adam learning rate 0.001, and eight epochs. No augmentation was used. For each model, the checkpoint with the lowest validation cross-entropy is evaluated on the held-out test set. Macro-F1 averages the individual class F1 scores with equal weight.

## Results

| Model | Selected epoch | Validation accuracy | Test accuracy | Test macro-F1 | Test loss | Parameters (total / trainable) | CPU fit time |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN from scratch | 8 | 88.50% | **87.32%** | **0.8711** | **0.3579** | 30,234 / 30,234 | 52.83 s |
| EfficientNet-B0, ImageNet weights, frozen backbone | 8 | 86.85% | 85.66% | 0.8559 | 0.4055 | 4,020,358 / 12,810 | 29.08 s |

The scratch CNN classified 4,366 test images correctly, compared with 4,283 for EfficientNet-B0, a difference of 1.66 percentage points. EfficientNet-B0 finished its fit faster because its frozen features were computed once for training and validation; those 28.18 seconds are included in its fit time. Both models confused similar upper-body garments such as shirts, pullovers and coats. The scratch CNN can adapt all of its weights, whereas EfficientNet-B0 can only adapt its new linear head. Its ImageNet features were originally optimized for larger color images, while this test uses upscaled grayscale inputs. This single-seed experiment compares two practical CPU pipelines; it does not isolate pretraining or show that a fully fine-tuned EfficientNet would perform worse. Fit time includes training and validation, and excludes dataset/model downloads, model setup and test evaluation.

![Accuracy and loss curves for the scratch CNN and EfficientNet-B0](learning_curves.png)

![Two confusion matrices comparing predictions on the same test set](confusion_matrices.png)

## Run it

Use Python 3.10 on Linux or Windows x86-64. The included CPU requirements match the reference run. From this exercise folder:

```bash
python -m pip install -r requirements.txt
python train.py
python plot.py
```

Or start Jupyter in this folder and run all cells in [fashion_mnist_comparison.ipynb](fashion_mnist_comparison.ipynb). A network connection is needed on the first run for Fashion-MNIST and the torchvision checkpoint. New runs write to `reproduced/` instead of replacing the published metrics. Timing may vary by machine. The reference files in this folder include epoch-level metrics (`cnn.json`, `efficientnet.json`), index-level test predictions (`*_test_predictions.csv`), split indices (`split.json`), and the environment and training configuration (`run_config.json`). The split manifest uses zero-based indices in the named official split.

## Sources

- Xiao, Rasul and Vollgraf, [Fashion-MNIST](https://arxiv.org/abs/1708.07747) ([dataset files](https://github.com/zalandoresearch/fashion-mnist/)).
- Torchvision, [EfficientNet-B0 and ImageNet-1K V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html).
