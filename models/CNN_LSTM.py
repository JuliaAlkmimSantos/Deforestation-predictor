import torch
import torch.nn as nn
from torchvision import models


class CNN_LSTM(nn.Module):

    def __init__(self, bands_per_step, hidden_size=128, num_lstm_layers=2):
        super(CNN_LSTM, self).__init__()

        # CNN feature extractor — shared across all time steps
        # uses ResNet-18 backbone without the classification head
        resnet = models.resnet18(weights=None)
        resnet.conv1 = nn.Conv2d(
            bands_per_step, 64,
            kernel_size=7, stride=2, padding=3, bias=False
        )
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])
        # output per time step: (batch, 512, 1, 1)

        # LSTM to learn temporal evolution of spatial features
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=0.3 if num_lstm_layers > 1 else 0.0
        )

        # Temporal attention — learns which years matter most
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Final classifier
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x shape: (batch, time_steps, bands_per_step, H, W)
        batch_size, time_steps, C, H, W = x.shape

        # Extract spatial features from each time step
        cnn_features = []
        for t in range(time_steps):
            feat = self.cnn(x[:, t, :, :, :])    # (batch, 512, 1, 1)
            feat = feat.view(batch_size, -1)       # (batch, 512)
            cnn_features.append(feat)

        # Stack into temporal sequence: (batch, time_steps, 512)
        cnn_features = torch.stack(cnn_features, dim=1)

        # Learn temporal patterns: (batch, time_steps, hidden_size)
        lstm_out, _ = self.lstm(cnn_features)

        # Attention weighting over time steps
        attn_weights = self.attention(lstm_out)              # (batch, time_steps, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)   # normalize across time

        # Weighted sum of all time steps: (batch, hidden_size)
        context = torch.sum(lstm_out * attn_weights, dim=1)

        # Classify
        out = self.fc(context)
        return out
