import torch
from torch import nn

GENRES = ("electronic classical pop rock reggae hiphop ambient jazz metal "
          "folk soundtrack experimental easylistening blues funk").split()


def conv_block(inputs, outputs, double=False):
    layers = []
    for _ in range(2 if double else 1):
        layers.extend([
            nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
        ])
        inputs = outputs
    layers.append(nn.MaxPool2d(kernel_size=2))
    return nn.Sequential(*layers)


class GenreCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64, double=True),
            conv_block(64, 128, double=True),
            conv_block(128, 256, double=True),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(256 * 4, len(GENRES)),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_model(state, device):
    if state["config"]["genres"] != GENRES:
        raise ValueError("Порядок жанров в модели не совпадает с текущим")
    model = GenreCNN()
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def track_probabilities(logits, lengths):
    probabilities = torch.softmax(logits, dim=1)
    return torch.stack([part.mean(dim=0) for part in probabilities.split(lengths)])
