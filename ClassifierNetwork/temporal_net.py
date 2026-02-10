#!/usr/bin/env python3
"""
3D CNN architecture for temporal behavior classification.

Uses 3D convolutions to process sequences of N frames, capturing both
spatial and temporal patterns for behavior recognition.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3x3(in_planes, out_planes, stride=1):
    """3x3x3 convolution with padding."""
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False
    )


def conv1x1x1(in_planes, out_planes, stride=1):
    """1x1x1 convolution."""
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=False
    )


class BasicBlock3D(nn.Module):
    """
    Basic residual block for 3D ResNet.

    Contains two 3D convolutions with batch normalization and ReLU,
    with a skip connection.
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(BasicBlock3D, self).__init__()
        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet3D(nn.Module):
    """
    3D ResNet for video/sequence classification.

    Adapted from 2D ResNet to use 3D convolutions for spatio-temporal
    feature extraction.
    """

    def __init__(
        self,
        block,
        layers,
        num_classes=5,
        temporal_window=5,
        in_channels=3,
        zero_init_residual=False
    ):
        """
        Initialize ResNet3D.

        Args:
            block: Block type (BasicBlock3D)
            layers: Number of blocks in each layer [2, 2, 2, 2] for ResNet18
            num_classes: Number of output classes
            temporal_window: Number of input frames (depth dimension)
            in_channels: Number of input channels (3 for RGB)
            zero_init_residual: Zero-initialize residual connections
        """
        super(ResNet3D, self).__init__()
        self.in_planes = 64
        self.temporal_window = temporal_window

        # Initial convolution: process [B, 3, N, H, W]
        # Use asymmetric kernel to preserve temporal dimension initially
        self.conv1 = nn.Conv3d(
            in_channels,
            64,
            kernel_size=(3, 7, 7),
            stride=(1, 2, 2),
            padding=(1, 3, 3),
            bias=False
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1)
        )

        # Residual layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Global average pooling, dropout and classifier
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock3D):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        """Create a residual layer with multiple blocks."""
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1x1(self.in_planes, planes * block.expansion, stride),
                nn.BatchNorm3d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [B, N, 3, H, W] where N is temporal_window

        Returns:
            Log-softmax output of shape [B, num_classes]
        """
        # Permute from [B, N, C, H, W] to [B, C, N, H, W] for 3D conv
        x = x.permute(0, 2, 1, 3, 4)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        return F.log_softmax(x, dim=1)

    def get_cam_layer(self):
        """
        Get the layer to use for Class Activation Mapping.

        Returns the last conv layer in layer4 for CAM visualization.
        """
        return self.layer4[-1].conv2


class TemporalNet(nn.Module):
    """
    Temporal behavior classification network.

    Wraps ResNet3D with class management for saving/loading.
    """

    def __init__(self, cfg, args, classes=None, state_dict=None, temporal_window=5):
        """
        Initialize TemporalNet.

        Args:
            cfg: Configuration dictionary (can be None)
            args: Arguments (can be None)
            classes: Dictionary mapping class names to indices
            state_dict: Pre-trained weights to load
            temporal_window: Number of frames in input sequence
        """
        super(TemporalNet, self).__init__()

        assert classes is not None or state_dict is not None, \
            "Error: Need either classes or state_dict specified"

        if classes is not None:
            self.classes = classes
            self.temporal_window = temporal_window
        else:
            # Load from state dict (chicken/egg problem)
            self.classes = None
            self.temporal_window = temporal_window
            self.load_state_dict(state_dict, strict=False)
            assert self.classes is not None, "Error: No classes in state dict"

        # Get temporal_window from args if available
        if args is not None and hasattr(args, 'temporal_window'):
            self.temporal_window = args.temporal_window

        # Create ResNet3D backbone
        self.resnet3d = ResNet3D(
            BasicBlock3D,
            [2, 2, 2, 2],  # ResNet-18 configuration
            num_classes=len(self.classes),
            temporal_window=self.temporal_window
        )

        # Load state dict if provided
        if state_dict is not None:
            self.load_state_dict(state_dict, strict=True)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [B, N, 3, H, W]

        Returns:
            Log-softmax output of shape [B, num_classes]
        """
        return self.resnet3d(x)

    def get_cam_layer(self):
        """Get the layer for Class Activation Mapping."""
        return self.resnet3d.get_cam_layer()

    def get_extra_state(self):
        """Save extra state (classes and temporal_window) with model."""
        return {
            'classes': self.classes,
            'temporal_window': self.temporal_window
        }

    def set_extra_state(self, state):
        """Load extra state from saved model."""
        if isinstance(state, dict):
            self.classes = state.get('classes')
            self.temporal_window = state.get('temporal_window', 5)
        else:
            # Backwards compatibility with older format
            self.classes = state


def temporal_net(cfg, args, classes=None, state_dict=None):
    """
    Factory function to create TemporalNet.

    Args:
        cfg: Configuration dictionary
        args: Arguments with temporal_window
        classes: Class dictionary
        state_dict: Pre-trained weights

    Returns:
        TemporalNet instance
    """
    temporal_window = 5
    if args is not None and hasattr(args, 'temporal_window'):
        temporal_window = args.temporal_window

    return TemporalNet(
        cfg,
        args,
        classes=classes,
        state_dict=state_dict,
        temporal_window=temporal_window
    )
