import torch
import torch.nn as nn
#this class defines the emotioncnn model that i use in my project
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)

        # Global Average Pooling reduces dimensions
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully connected layers with Dropout for regularization
        self.fc1 = nn.Linear(512, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Apply convolution -> batch norm -> ReLU -> Max Pooling
        x = self.pool_and_relu(self.bn1(self.conv1(x))) # 48x48 -> 24x24
        x = self.pool_and_relu(self.bn2(self.conv2(x))) # 24x24 -> 12x12
        x = self.pool_and_relu(self.bn3(self.conv3(x))) # 12x12 -> 6x6
        x = self.pool_and_relu(self.bn4(self.conv4(x))) # 6x6 -> 3x3
        
        # No pooling after the last convolutional layer
        x = torch.relu(self.bn5(self.conv5(x)))
        
        # Global Average Pooling to 1x1
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.dropout1(torch.relu(self.bn_fc1(self.fc1(x))))
        x = self.fc2(x)
        return x

    def pool_and_relu(self, x):
        return torch.relu(torch.max_pool2d(x, 2))