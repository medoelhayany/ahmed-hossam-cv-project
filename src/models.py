"""تعريف الموديلات الثلاثة: CNN بسيط من الصفر، ResNet18 و MobileNetV2 بـ transfer learning."""
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """شبكة صغيرة من الصفر: 4 بلوكات conv + global average pooling."""

    def __init__(self, width=16, dropout=0.3):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(block(3, width), block(width, width * 2),
                                      block(width * 2, width * 4), block(width * 4, width * 8))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(width * 8, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name == "simple_cnn":
        return SimpleCNN()
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m
    if name == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
        return m
    raise ValueError(f"موديل غير معروف: {name}")


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    """حجم الأوزان بالـ float32."""
    return param_count(model) * 4 / 1e6
