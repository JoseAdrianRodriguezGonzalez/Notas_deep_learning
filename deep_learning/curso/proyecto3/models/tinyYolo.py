import torch
import torch.nn as nn
class ConvBlock(nn.Module):
    def __init__(self,in_channels: int,out_channels: int,stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=stride,padding=1,bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class TinyYOLO(nn.Module):
    def __init__(self, num_classes: int, grid_size: int = 13):
        super().__init__()
        self.grid_size = grid_size
        self.backbone = nn.Sequential(
            ConvBlock(3, 16, stride=2),
            ConvBlock(16, 32, stride=2),
            ConvBlock(32, 64, stride=2),
            ConvBlock(64, 128, stride=2),
            ConvBlock(128, 256, stride=2),
        )
        self.head = nn.Conv2d(
            256,
            5 + num_classes,
            kernel_size=1,
        )

    def forward(self, x):
        features = self.backbone(x)
        predictions = self.head(features)
        # [B, 5+C, S, S] -> [B, S, S, 5+C]
        predictions = predictions.permute(0, 2, 3, 1)
        return predictions
