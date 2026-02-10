#!/usr/bin/env python3
"""
PyTorch DataLoader for temporal sequences.

Loads N consecutive frames as a tensor of shape [N, 3, H, W] and applies
consistent augmentations across all frames in a sequence to maintain
temporal coherence.
"""
import torch
from torchvision import transforms, io
import json
import os


class TemporalDataset(torch.utils.data.Dataset):
    """
    Dataset for loading temporal sequences of frames.

    Each sequence contains N consecutive frames centered on a tracked animal,
    with the behavior label taken from the last frame.
    """

    def __init__(self, folder, transform=None, temporal_window=5):
        """
        Initialize the temporal dataset.

        Args:
            folder: Path to dataset folder containing annotations.json
            transform: Optional transform to apply to each frame
            temporal_window: Expected number of frames per sequence
        """
        super(TemporalDataset, self).__init__()
        self.folder = folder
        self.transform = transform
        self.temporal_window = temporal_window

        # Load annotations
        annotations_path = os.path.join(folder, 'annotations.json')
        with open(annotations_path, 'r') as f:
            self.annotations = json.load(f)

        # Build class index mapping
        self.classes = {}
        for i, c in enumerate(self.annotations['classes']):
            self.classes[c] = i

        # Verify temporal window matches
        if 'temporal_window' in self.annotations:
            if self.annotations['temporal_window'] != temporal_window:
                print(f"Warning: Dataset temporal_window ({self.annotations['temporal_window']}) "
                      f"differs from requested ({temporal_window})")

    def __len__(self):
        return len(self.annotations['sequences'])

    def __getitem__(self, index):
        """
        Load a sequence of frames.

        Returns:
            sequence: Tensor of shape [N, 3, H, W] with values in [0, 1]
            label: Class index as tensor
        """
        item = self.annotations['sequences'][index]

        # Load all frames in the sequence
        frames = []
        for frame_path in item['frames']:
            full_path = os.path.join(self.folder, frame_path)
            frame = io.read_image(full_path).to(torch.float32) / 255.0
            frames.append(frame)

        # Stack frames: [N, 3, H, W]
        sequence = torch.stack(frames, dim=0)

        # Check for NaN values
        if sequence.isnan().any():
            print(f"Warning: Sequence {index} contains NaN values")

        # Apply transform consistently to all frames
        if self.transform:
            sequence = self.transform(sequence)

        if sequence.isnan().any():
            print(f"Warning: Sequence {index} contains NaN values AFTER transforms")

        # Get class label
        class_label = torch.tensor(self.classes[item['class']], dtype=torch.long)

        return sequence.detach(), class_label.detach()


class TemporalAugmentation(torch.nn.Module):
    """
    Augmentation module that applies consistent transforms across a sequence.

    Takes input of shape [N, 3, H, W] and applies the same random transform
    to all N frames to maintain temporal coherence.
    """

    def __init__(self, crop_size=300, crop_padding=15, rotation_degrees=30):
        super(TemporalAugmentation, self).__init__()
        self.crop_size = crop_size
        self.crop_padding = crop_padding
        self.rotation_degrees = rotation_degrees

    def forward(self, x):
        """
        Apply augmentations to a sequence of frames.

        Args:
            x: Tensor of shape [N, 3, H, W]

        Returns:
            Augmented tensor of same shape
        """
        N, C, H, W = x.shape

        # Random horizontal flip (same for all frames)
        if torch.rand(1) > 0.5:
            x = torch.flip(x, dims=[3])  # Flip width dimension

        # Random color jitter (same parameters for all frames)
        if torch.rand(1) > 0.5:
            # Brightness
            brightness_factor = 1.0 + (torch.rand(1).item() - 0.5) * 0.2
            x = x * brightness_factor
            x = torch.clamp(x, 0, 1)

        # Random Gaussian blur (same for all frames)
        if torch.rand(1) > 0.8:
            # Apply to each frame individually but with same kernel
            kernel_size = 5
            sigma = torch.rand(1).item() * 1.9 + 0.1
            blur = transforms.GaussianBlur(kernel_size, sigma)
            x = torch.stack([blur(x[i]) for i in range(N)], dim=0)

        # Random rotation (same angle for all frames)
        if torch.rand(1) > 0.5:
            angle = (torch.rand(1).item() - 0.5) * 2 * self.rotation_degrees
            # Reshape for rotation: [N*C, 1, H, W] -> rotate -> reshape back
            x_flat = x.view(N * C, 1, H, W)
            rotated = transforms.functional.rotate(
                x_flat.view(N, C, H, W),
                angle,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0
            )
            x = rotated

        # Random crop (same crop for all frames)
        if self.crop_padding > 0:
            # Pad and then crop
            pad = transforms.Pad(self.crop_padding, padding_mode='symmetric')
            x_padded = torch.stack([pad(x[i]) for i in range(N)], dim=0)

            # Random crop position (same for all frames)
            _, _, Hp, Wp = x_padded.shape
            top = torch.randint(0, Hp - self.crop_size + 1, (1,)).item()
            left = torch.randint(0, Wp - self.crop_size + 1, (1,)).item()

            x = x_padded[:, :, top:top + self.crop_size, left:left + self.crop_size]

        return x


def get_temporal_train_transform(crop_size=300, crop_padding=15):
    """
    Get training transform for temporal sequences.

    Returns a transform that applies consistent augmentations
    across all frames in a sequence.
    """
    return TemporalAugmentation(
        crop_size=crop_size,
        crop_padding=crop_padding,
        rotation_degrees=30
    )


def get_temporal_test_transform():
    """
    Get test transform for temporal sequences.

    Returns None (no augmentation) for testing.
    """
    return None


def temporalTrainLoader(cfg, args):
    """
    Create training DataLoader for temporal sequences.

    Args:
        cfg: Configuration dictionary with train_kwargs
        args: Arguments with traindata and temporal_window

    Returns:
        DataLoader for training
    """
    temporal_window = getattr(args, 'temporal_window', 5)
    tf = get_temporal_train_transform()
    dataset = TemporalDataset(
        args.traindata,
        transform=tf,
        temporal_window=temporal_window
    )
    return torch.utils.data.DataLoader(dataset, **cfg['train_kwargs'])


def temporalTestLoader(cfg, args):
    """
    Create test/validation DataLoader for temporal sequences.

    Args:
        cfg: Configuration dictionary with test_kwargs
        args: Arguments with testdata and temporal_window

    Returns:
        DataLoader for testing
    """
    temporal_window = getattr(args, 'temporal_window', 5)
    tf = get_temporal_test_transform()
    dataset = TemporalDataset(
        args.testdata,
        transform=tf,
        temporal_window=temporal_window
    )
    return torch.utils.data.DataLoader(dataset, **cfg['test_kwargs'])
