import torch
from torch import nn


class CNN1(nn.Module):
    def __init__(self):
        super(CNN1, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.BatchNorm2d(num_features=32)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.norm2 = nn.BatchNorm2d(num_features=64)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.norm3 = nn.BatchNorm2d(num_features=128)
        self.act3 = nn.ReLU()

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # self.fc0 = nn.Linear(128, 64)
        # self.fc_norm0 = nn.BatchNorm1d(num_features=64)
        # self.fc_act0 = nn.ReLU()

        self.fc1 = nn.Linear(128, 16)
        self.fc_norm1 = nn.BatchNorm1d(num_features=16)
        self.fc_act1 = nn.ReLU()

        # self.fc2 = nn.Linear(64, 16)
        # self.fc_norm2 = nn.BatchNorm1d(num_features=16)
        # self.fc_act2 = nn.ReLU()

        # self.fc3 = nn.Linear(16, 8)
        # self.fc_norm3 = nn.BatchNorm1d(num_features=8)
        # self.fc_act3 = nn.ReLU()

        self.fc4 = nn.Linear(16, 2)
        self.fc_norm4 = nn.BatchNorm1d(num_features=2)
        self.final_act = nn.Sigmoid()

    def forward(self, inputs):
        x = self.conv1(inputs)
        # x = self.norm1(x)
        x = self.act1(x)

        x = self.conv2(x)
        # x = self.norm2(x)
        x = self.act2(x)

        x = self.conv3(x)
        # x = self.norm3(x)
        x = self.act3(x)

        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        # x = self.fc_norm1(x)
        x = self.fc_act1(x)

        # x = self.fc2(x)
        # x = self.fc_norm2(x)
        # x = self.fc_act2(x)

        # x = self.fc3(x)
        # x = self.fc_norm3(x)
        # x = self.fc_act3(x)

        x = self.fc4(x)
        # x = self.fc_norm4(x)
        return self.final_act(x)


class CNN2(nn.Module):
    def __init__(self):
        super(CNN2, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.BatchNorm2d(num_features=32)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.norm2 = nn.BatchNorm2d(num_features=64)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.norm3 = nn.BatchNorm2d(num_features=128)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.norm4 = nn.BatchNorm2d(num_features=256)
        self.act4 = nn.ReLU()
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)
        self.norm5 = nn.BatchNorm2d(num_features=512)
        self.act5 = nn.ReLU()

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # self.fc0 = nn.Linear(128, 64)
        # self.fc_norm0 = nn.BatchNorm1d(num_features=64)
        # self.fc_act0 = nn.ReLU()

        self.fc1 = nn.Linear(512, 32)
        self.fc_norm1 = nn.BatchNorm1d(num_features=32)
        self.fc_act1 = nn.ReLU()

        # self.fc2 = nn.Linear(64, 16)
        # self.fc_norm2 = nn.BatchNorm1d(num_features=16)
        # self.fc_act2 = nn.ReLU()

        # self.fc3 = nn.Linear(16, 8)
        # self.fc_norm3 = nn.BatchNorm1d(num_features=8)
        # self.fc_act3 = nn.ReLU()

        self.fc4 = nn.Linear(32, 2)
        self.fc_norm4 = nn.BatchNorm1d(num_features=2)
        self.final_act = nn.Sigmoid()

    def forward(self, inputs):
        x = self.conv1(inputs)
        # x = self.norm1(x)
        x = self.act1(x)

        x = self.conv2(x)
        # x = self.norm2(x)
        x = self.act2(x)

        x = self.conv3(x)
        # x = self.norm3(x)
        x = self.act3(x)

        x = self.conv4(x)
        # x = self.norm4(x)
        x = self.act4(x)

        x = self.conv5(x)
        # x = self.norm5(x)
        x = self.act5(x)

        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        # x = self.fc_norm1(x)
        x = self.fc_act1(x)

        # x = self.fc2(x)
        # x = self.fc_norm2(x)
        # x = self.fc_act2(x)

        # x = self.fc3(x)
        # x = self.fc_norm3(x)
        # x = self.fc_act3(x)

        x = self.fc4(x)
        # x = self.fc_norm4(x)
        return self.final_act(x)
