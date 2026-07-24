import torch.nn as nn
from torch.quantization import QuantStub, DeQuantStub

try:
    from src.config import config
except ImportError:
    from config import config


class Fusable_Simple_CNN(nn.Module):
    def __init__(self, num_classes=None):
        super().__init__()
        mc = config.model
        if num_classes is None:
            num_classes = mc.num_classes

        ch = mc.conv_channels          # e.g. [32, 64, 128]
        in_c = mc.input_channels       # 3
        k, p = mc.kernel_size, mc.padding

        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(in_c, ch[0], kernel_size=k, padding=p)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(ch[0], ch[1], kernel_size=k, padding=p)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(ch[1], ch[2], kernel_size=k, padding=p)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(mc.flattened_size(config.data.image_size), mc.fc_hidden)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(mc.fc_hidden, num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = x.reshape(x.size(0), -1)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x