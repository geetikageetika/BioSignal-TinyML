import torch
import torch.nn as nn

class TinyCNN1D(nn.Module):
    """
    Ultra-lightweight CNN for embedded microcontrollers.
    Model weight file footprint is less than 100 KB.
    """
    def __init__(self, num_classes=2):
        super(TinyCNN1D, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = self.features(x)
        x = x.squeeze(-1)
        return self.fc(x)