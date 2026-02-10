#!/usr/bin/env python3
"""
Temporal behavior classifier wrapper for GUI inference.

This module provides a wrapper around the temporal 3D CNN classifier
that manages frame buffers for each tracked object and provides
behavior predictions based on temporal context.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import torchvision


class BasicBlock3D(nn.Module):
    """Basic residual block for 3D ResNet."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(BasicBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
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
    """3D ResNet for sequence classification."""

    def __init__(self, block, layers, num_classes=5, temporal_window=5, in_channels=3):
        super(ResNet3D, self).__init__()
        self.in_planes = 64
        self.temporal_window = temporal_window

        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = x.permute(0, 2, 1, 3, 4)  # [B, N, C, H, W] -> [B, C, N, H, W]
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
        x = self.fc(x)
        return F.log_softmax(x, dim=1)


class TemporalNet(nn.Module):
    """Temporal behavior classification network wrapper."""

    def __init__(self, cfg, args, classes=None, state_dict=None, temporal_window=5):
        super(TemporalNet, self).__init__()

        assert classes is not None or state_dict is not None, \
            "Error: Need either classes or state_dict specified"

        if classes is not None:
            self.classes = classes
            self.temporal_window = temporal_window
        else:
            self.classes = None
            self.temporal_window = temporal_window
            self.load_state_dict(state_dict, strict=False)
            assert self.classes is not None, "Error: No classes in state dict"

        if args is not None and hasattr(args, 'temporal_window'):
            self.temporal_window = args.temporal_window

        self.resnet3d = ResNet3D(
            BasicBlock3D,
            [2, 2, 2, 2],
            num_classes=len(self.classes),
            temporal_window=self.temporal_window
        )

        if state_dict is not None:
            self.load_state_dict(state_dict, strict=True)

    def forward(self, x):
        return self.resnet3d(x)

    def get_extra_state(self):
        return {'classes': self.classes, 'temporal_window': self.temporal_window}

    def set_extra_state(self, state):
        if isinstance(state, dict):
            self.classes = state.get('classes')
            self.temporal_window = state.get('temporal_window', 5)
        else:
            self.classes = state


class TemporalClassifier:
    """
    Temporal classifier manager for GUI inference.

    Manages frame buffers for each tracked object and provides
    behavior predictions when enough frames have been collected.
    """

    def __init__(self, model_path, device, temporal_window=5):
        """
        Initialize the temporal classifier.

        Args:
            model_path: Path to trained model weights
            device: Torch device to use for inference
            temporal_window: Number of frames required for prediction
        """
        self.device = device
        self.temporal_window = temporal_window
        self.frame_buffers = {}  # {object_id: deque of frames}
        self.classes = []

        # Load model
        weights = torch.load(model_path, map_location=device)
        self.model = TemporalNet(None, None, state_dict=weights)
        self.model = self.model.to(device)
        self.model.eval()

        # Get class names
        extra_state = self.model.get_extra_state()
        if isinstance(extra_state, dict):
            self.classes = list(extra_state.get('classes', {}).keys())
            self.temporal_window = extra_state.get('temporal_window', temporal_window)
        else:
            self.classes = list(extra_state.keys()) if extra_state else []

        # Resize transform
        self.resizer = torchvision.transforms.Resize(
            (300, 300),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
            antialias=True
        )

    def add_frame(self, object_id, frame_tensor):
        """
        Add a frame to an object's buffer.

        Args:
            object_id: Unique identifier for the tracked object
            frame_tensor: Cropped frame tensor [3, H, W] in [0, 1] range
        """
        if object_id not in self.frame_buffers:
            self.frame_buffers[object_id] = deque(maxlen=self.temporal_window)

        # Resize frame to expected size
        frame_resized = self.resizer(frame_tensor)
        self.frame_buffers[object_id].append(frame_resized.cpu())

    def can_predict(self, object_id):
        """
        Check if enough frames are available for prediction.

        Args:
            object_id: Object identifier

        Returns:
            True if temporal_window frames are available
        """
        if object_id not in self.frame_buffers:
            return False
        return len(self.frame_buffers[object_id]) >= self.temporal_window

    def predict(self, object_id):
        """
        Make a behavior prediction for an object.

        Args:
            object_id: Object identifier

        Returns:
            Tuple of (predicted_class_index, class_name, confidence) or None
        """
        if not self.can_predict(object_id):
            return None

        # Stack frames into sequence tensor [N, 3, H, W]
        frames = list(self.frame_buffers[object_id])
        sequence = torch.stack(frames, dim=0)  # [N, 3, H, W]
        sequence = sequence.unsqueeze(0).to(self.device)  # [1, N, 3, H, W]

        with torch.no_grad():
            output = self.model(sequence)
            probs = torch.exp(output)  # Convert log-softmax to probabilities
            confidence, pred_idx = probs.max(dim=1)

            pred_idx = pred_idx.item()
            confidence = confidence.item()

            # Get class name
            if pred_idx < len(self.classes):
                class_name = self.classes[pred_idx]
            else:
                class_name = str(pred_idx)

            return pred_idx, class_name, confidence

    def clear_buffer(self, object_id):
        """
        Clear the frame buffer for an object.

        Args:
            object_id: Object identifier to clear
        """
        if object_id in self.frame_buffers:
            del self.frame_buffers[object_id]

    def clear_all_buffers(self):
        """Clear all frame buffers."""
        self.frame_buffers.clear()

    def get_buffer_status(self, object_id):
        """
        Get the buffer fill status for an object.

        Args:
            object_id: Object identifier

        Returns:
            Tuple of (current_frames, required_frames)
        """
        if object_id not in self.frame_buffers:
            return 0, self.temporal_window
        return len(self.frame_buffers[object_id]), self.temporal_window

    def cleanup_stale_buffers(self, active_object_ids):
        """
        Remove buffers for objects that are no longer being tracked.

        Args:
            active_object_ids: Set of currently active object IDs
        """
        stale_ids = [oid for oid in self.frame_buffers if oid not in active_object_ids]
        for oid in stale_ids:
            del self.frame_buffers[oid]


def load_temporal_classifier(model_path, device, temporal_window=5):
    """
    Load a temporal classifier from weights file.

    Args:
        model_path: Path to trained model weights
        device: Torch device
        temporal_window: Number of frames (will be overridden by model if saved)

    Returns:
        TemporalClassifier instance
    """
    return TemporalClassifier(model_path, device, temporal_window)
