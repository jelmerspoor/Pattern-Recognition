import torch.nn as nn


def get_model(model_name, num_classes, in_channels=1):
    """
    Returns a model instance based on the model_name and number of classes.
    """
    if model_name == "CNN2D_Baseline":
        return CNN2D_Baseline(num_classes=num_classes, in_channels=in_channels)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


class CNN2D_Baseline(nn.Module):
    """
    A simple baseline 2D CNN model for audio classification.
    """

    def __init__(self, num_classes, in_channels=1):
        super().__init__()

        # Three layers of simple 3x3 filters with a 2x2 pooling layer
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Creating a very simple classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    # How the data is passed through the model
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
