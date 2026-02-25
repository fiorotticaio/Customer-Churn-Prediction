import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class ChurnPredictor(nn.Module):
    def __init__(self, input_size):
        super(ChurnPredictor, self).__init__()

        self.layer1 = nn.Linear(input_size, 128)
        self.bn1 = nn.BatchNorm1d(128)

        self.layer2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)

        self.layer3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)

        self.layer4 = nn.Linear(32, 16)

        self.output = nn.Linear(16, 1)

        self.dropout = nn.Dropout(0.3)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.bn1(self.layer1(x))
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.bn2(self.layer2(x))
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.bn3(self.layer3(x))
        x = torch.relu(x)

        x = torch.relu(self.layer4(x))

        x = torch.sigmoid(self.output(x))

        return x


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0