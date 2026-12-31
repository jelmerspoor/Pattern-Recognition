import torch
import torch.nn as nn


def get_model(model_name, num_classes, in_channels=1, pooling="avg"):
    """
    Returns a model instance based on the model_name and number of classes.
    pooling is the global pooling before the classifier, one of POOLINGS.
    """
    if model_name == "CNN2D_Baseline":
        return CNN2D_Baseline(num_classes=num_classes, in_channels=in_channels, pooling=pooling)
    elif model_name == "ResNet18":
        return ResNet18(num_classes=num_classes, in_channels=in_channels, pooling=pooling)
    elif model_name == "PANN":
        if in_channels != 1 or pooling != "avg":
            raise ValueError("PANN takes raw audio; --delta and --pooling do not apply")
        return PANN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


class GlobalCombinedPooling(nn.Module):
    def __init__(self):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        avg = self.avg_pool(x)
        max_values = self.max_pool(x)

        return avg + max_values


# Global pooling layers that can be chosen with --pooling; each gives [batch, channels, 1, 1]
POOLINGS = {
    "avg": lambda: nn.AdaptiveAvgPool2d((1, 1)),  # baseline
    "max": lambda: nn.AdaptiveMaxPool2d((1, 1)),
    "combined": GlobalCombinedPooling,
}


class ResNet18(nn.Module):
    """
    ImageNet-pretrained ResNet18 on spectrograms (ported from Jelmer's ResNet branch).
    """

    def __init__(self, num_classes, in_channels=1, pooling="avg"):
        super().__init__()
        from torchvision import models  # only needed for this model

        self.net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Adapt the input layer to spectrograms, reusing the pretrained weights averaged over RGB
        rgb = self.net.conv1.weight.detach()
        self.net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.net.conv1.weight.copy_(rgb.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1) / in_channels)

        self.net.avgpool = POOLINGS[pooling]()
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x):
        return self.net(x)


class PANN(nn.Module):
    """
    CNN14 pretrained on AudioSet (ported from Jelmer's PANN branch). Takes raw 32 kHz audio
    [batch, samples] and computes its own log-mel spectrogram; in training mode CNN14 also
    applies its built-in SpecAugment and dropout.
    """

    WEIGHTS = "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"

    def __init__(self, num_classes):
        super().__init__()
        from panns_inference.models import Cnn14  # only needed for this model

        self.backbone = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64,
                              fmin=50, fmax=14000, classes_num=527)
        checkpoint = torch.hub.load_state_dict_from_url(
            self.WEIGHTS, map_location="cpu", file_name="Cnn14_mAP=0.431.pth", weights_only=True
        )
        self.backbone.load_state_dict(checkpoint["model"])
        self.backbone.fc_audioset = nn.Identity()  # drop the AudioSet head
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x)["embedding"])


class CNN2D_Baseline(nn.Module):
    """
    A simple baseline 2D CNN model for audio classification.
    """

    def __init__(self, num_classes, in_channels=1, pooling="avg"):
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

            POOLINGS[pooling]()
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
