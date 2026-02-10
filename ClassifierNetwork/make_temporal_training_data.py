#!/usr/bin/env python3
"""
Generate temporal training dataset for multi-frame behavior classification.

This script creates sequences of N consecutive frames for each tracked animal.
- Splits data by ZEBRA ID (Option A: each zebra in only ONE of train/val/test)
- Targets 2000 sequences per class with augmentation
- Augmentation order: flip, jitter, rotation, noise, zoom/crop
- All augmentations are applied consistently across all frames in a sequence
"""
import argparse
import os
import re
import json
import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as TF
from collections import defaultdict
from PIL import Image
import random


def add(array, key, num):
    """Increment counter in dictionary."""
    if key in array:
        array[key] += num
    else:
        array[key] = num


def loadImage(filename):
    """Load image as torch tensor [C, H, W]."""
    return torchvision.io.read_image(filename)


def saveImage(filename, image):
    """Save torch tensor as JPEG image."""
    # Ensure tensor is uint8
    if image.dtype != torch.uint8:
        image = image.clamp(0, 255).to(torch.uint8)
    return torchvision.io.write_jpeg(image, filename, 99)


def scale(image, dimensions):
    """Resize image to given dimensions (w, h)."""
    w, h = dimensions
    t = torchvision.transforms.Resize(
        (h, w),
        torchvision.transforms.InterpolationMode.BILINEAR,
        antialias=True
    )
    return t(image)


def crop(image, dimensions):
    """Crop image centered on (x, y) with size (w, h), using reflection padding."""
    x, y, w, h = dimensions
    if w > h:
        cw = int(w / 2) + 1
    else:
        cw = int(h / 2) + 1
    l = (x - int(w / 2)) + cw
    r = l + w
    t = (y - int(h / 2)) + cw
    b = t + h
    p = torchvision.transforms.Pad(cw, padding_mode='reflect')
    pimage = p(image)
    return pimage[:, t:b, l:r]


def extract_video_id(folder_path):
    """Extract video identifier from folder path."""
    return os.path.basename(os.path.normpath(folder_path))


def get_animal_class(label):
    """Extract animal class from label (e.g., 'zebra_12345' -> 'zebra')."""
    res = re.search(r"(.*)_[^_]*$", label)
    if res:
        return str(res[1])
    return label


def get_zebra_id(label):
    """Extract unique zebra ID from label (e.g., 'zebra_12345' -> '12345')."""
    res = re.search(r".*_([^_]*)$", label)
    if res:
        return str(res[1])
    return label


class TemporalAugmenter:
    """
    Applies consistent augmentations to all frames in a temporal sequence.
    Augmentation order: flip, jitter, rotation, noise, zoom/crop
    """

    def __init__(self, rng):
        self.rng = rng

    def augment_sequence(self, frames, aug_type):
        """
        Apply a specific augmentation to all frames consistently.

        Args:
            frames: list of torch tensors [C, H, W]
            aug_type: one of 'original', 'flip', 'jitter', 'rotation', 'noise', 'zoom'

        Returns:
            list of augmented tensors
        """
        if aug_type == 'original':
            return frames

        elif aug_type == 'flip':
            # Horizontal flip - same for all frames
            return [TF.hflip(f) for f in frames]

        elif aug_type == 'jitter':
            # Color jitter - same parameters for all frames
            brightness = self.rng.uniform(0.8, 1.2)
            contrast = self.rng.uniform(0.8, 1.2)
            saturation = self.rng.uniform(0.8, 1.2)
            hue = self.rng.uniform(-0.1, 0.1)

            augmented = []
            for f in frames:
                # Convert to float for adjustments
                f_float = f.float() / 255.0
                f_float = TF.adjust_brightness(f_float, brightness)
                f_float = TF.adjust_contrast(f_float, contrast)
                f_float = TF.adjust_saturation(f_float, saturation)
                f_float = TF.adjust_hue(f_float, hue)
                f_uint8 = (f_float * 255).clamp(0, 255).to(torch.uint8)
                augmented.append(f_uint8)
            return augmented

        elif aug_type == 'rotation':
            # Small rotation - same angle for all frames
            angle = self.rng.uniform(-10, 10)
            return [TF.rotate(f, angle, fill=0) for f in frames]

        elif aug_type == 'noise':
            # Gaussian noise - different noise per pixel but same intensity
            noise_std = self.rng.uniform(5, 15)
            augmented = []
            for f in frames:
                noise = torch.randn_like(f.float()) * noise_std
                f_noisy = (f.float() + noise).clamp(0, 255).to(torch.uint8)
                augmented.append(f_noisy)
            return augmented

        elif aug_type == 'zoom':
            # Random zoom/crop - same parameters for all frames
            scale_factor = self.rng.uniform(0.8, 1.0)
            _, H, W = frames[0].shape
            new_H = int(H * scale_factor)
            new_W = int(W * scale_factor)
            top = self.rng.integers(0, H - new_H + 1)
            left = self.rng.integers(0, W - new_W + 1)

            augmented = []
            for f in frames:
                cropped = TF.crop(f, top, left, new_H, new_W)
                resized = TF.resize(cropped, [H, W], antialias=True)
                augmented.append(resized)
            return augmented

        return frames


def main():
    parser = argparse.ArgumentParser(
        description='Create Temporal Behaviour Dataset from SmarterLabelme annotations'
    )
    parser.add_argument(
        'folder',
        type=str,
        nargs='+',
        help='Annotated video folder(s) to process'
    )
    parser.add_argument(
        'destination_folder',
        type=str,
        help='Folder to store sequences and JSON metadata'
    )
    parser.add_argument(
        '--temporal-window',
        type=int,
        default=5,
        help='Number of consecutive frames per sequence (default: 5)'
    )
    parser.add_argument(
        '--flags',
        type=str,
        help='Dictionary of behaviors in dataset and their target names',
        default='{"grazing":"grazing","standing":"standing","walking":"walking","running":"running"}'
    )
    parser.add_argument(
        '--exclude',
        type=str,
        help='List of behaviors to exclude if tagged',
        default='["auto_flag"]'
    )
    parser.add_argument(
        '--width',
        type=int,
        help='Output image width',
        default=300
    )
    parser.add_argument(
        '--height',
        type=int,
        help='Output image height',
        default=300
    )
    parser.add_argument(
        '--min-size',
        type=float,
        help='Minimum fraction of image taken by annotation',
        default=0.6
    )
    parser.add_argument(
        '--max-size',
        type=float,
        help='Maximum fraction of image taken by annotation',
        default=0.8
    )
    parser.add_argument(
        '--sequences-per-class',
        type=int,
        help='Target number of sequences per class (total, before split)',
        default=2000
    )
    parser.add_argument(
        '--unknown',
        type=int,
        help='Whether to include random crops as unknown class',
        default=1
    )
    parser.add_argument(
        '--random',
        type=int,
        help='Random seed for dataset generation',
        default=1337
    )
    parser.add_argument(
        '--train-percentage',
        type=float,
        help='Percentage of zebras for training',
        default=70
    )
    parser.add_argument(
        '--val-percentage',
        type=float,
        help='Percentage of zebras for validation',
        default=10
    )
    parser.add_argument(
        '--test-percentage',
        type=float,
        help='Percentage of zebras for testing',
        default=20
    )

    args = parser.parse_args()
    N = args.temporal_window

    rng = np.random.default_rng(seed=args.random)
    random.seed(args.random)
    torch.manual_seed(args.random)

    augmenter = TemporalAugmenter(rng)

    # Parse flags configuration
    try:
        args_flags = json.loads(args.flags)
    except Exception as e:
        print(f"Error parsing flags - invalid json string: {args.flags} - {e}")
        exit(1)
    if not isinstance(args_flags, dict):
        print(f"Error parsing flags - {args.flags} is not a dictionary")
        exit(1)

    try:
        args_exclude = json.loads(args.exclude)
    except Exception as e:
        print(f"Error parsing exclude flags - invalid json string: {args.exclude} - {e}")
        exit(1)
    if not isinstance(args_exclude, list):
        print(f"Error parsing flags - {args.exclude} is not a list")
        exit(1)

    print("=" * 60)
    print("TEMPORAL TRAINING DATA GENERATOR")
    print("=" * 60)
    print(f"Temporal window: {N} frames")
    print(f"Target: {args.sequences_per_class} sequences per class")
    print(f"Split: {args.train_percentage}/{args.val_percentage}/{args.test_percentage} (train/val/test)")
    print(f"Split by: ZEBRA ID (Option A - strict separation)")
    print("=" * 60)

    # Load all annotations from all folders
    all_annotations = {}
    filelists = {}

    for folder in args.folder:
        if not os.path.isdir(folder + '/Annotations'):
            print(f"Error: source annotation folder {folder} cannot be opened")
            exit(1)
        try:
            filelists[folder] = sorted([
                f for f in os.listdir(folder + '/Annotations')
                if re.search(r"\.json$", f) is not None
            ])
        except Exception as e:
            print(f"Error: Could not get annotations from {folder}: {e}")
            exit(1)

        video_id = extract_video_id(folder)
        if video_id not in all_annotations:
            all_annotations[video_id] = {}

        for f in filelists[folder]:
            frame_id = int(re.search(r"([0-9]*)\.json", f)[1])
            jdata = json.load(open(folder + '/Annotations/' + f))
            jdata['frame_id'] = frame_id
            jdata['frame_file'] = f
            jdata['frame_folder'] = folder
            all_annotations[video_id][frame_id] = jdata

    print(f"\nLoaded {len(all_annotations)} videos")
    for vid, frames in all_annotations.items():
        print(f"  {vid}: {len(frames)} frames")

    # Create destination directories
    if not os.path.isdir(args.destination_folder):
        try:
            os.makedirs(args.destination_folder)
        except Exception as e:
            print(f"Error: Cannot create destination folder {args.destination_folder}: {e}")
            exit(1)

    # Build temporal sequences per animal
    # Structure: {(video_id, animal_id): [(frame_id, shape, annotation_data), ...]}
    animal_tracks = defaultdict(list)

    for video_id, frames in all_annotations.items():
        for frame_id in sorted(frames.keys()):
            jdata = frames[frame_id]
            for shape in jdata['shapes']:
                animal_id = shape['label']
                animal_tracks[(video_id, animal_id)].append({
                    'frame_id': frame_id,
                    'shape': shape,
                    'jdata': jdata
                })

    print(f"\nFound {len(animal_tracks)} animal tracks")

    # Collect unique zebra IDs (across all videos)
    unique_zebra_ids = set()
    for (video_id, animal_id) in animal_tracks.keys():
        zebra_id = get_zebra_id(animal_id)
        unique_zebra_ids.add(zebra_id)

    unique_zebra_ids = list(unique_zebra_ids)
    rng.shuffle(unique_zebra_ids)

    print(f"Found {len(unique_zebra_ids)} unique zebra IDs")

    # Assign zebras to train/val/test sets (Option A: strict separation)
    zebra_to_set = {}
    n_zebras = len(unique_zebra_ids)
    n_train = int(n_zebras * args.train_percentage / 100)
    n_val = int(n_zebras * args.val_percentage / 100)

    for i, zid in enumerate(unique_zebra_ids):
        if i < n_train:
            zebra_to_set[zid] = 'train'
        elif i < n_train + n_val:
            zebra_to_set[zid] = 'val'
        else:
            zebra_to_set[zid] = 'test'

    # Count zebras per set
    set_counts = {'train': 0, 'val': 0, 'test': 0}
    for zid, dset in zebra_to_set.items():
        set_counts[dset] += 1

    print(f"\nZebra split:")
    print(f"  Train: {set_counts['train']} zebras")
    print(f"  Val: {set_counts['val']} zebras")
    print(f"  Test: {set_counts['test']} zebras")

    # Initialize behavior storage
    target_behaviours = {}
    for flag in args_flags:
        target_name = args_flags[flag]
        if target_name not in target_behaviours:
            target_behaviours[target_name] = {'train': [], 'val': [], 'test': []}

    # Statistics
    total_sequences = 0
    excluded_sequences = 0
    stats_classes = {}
    stats_flags = {}

    print(f"\nExtracting sequences from {len(animal_tracks)} animal tracks...")

    # Process each animal track
    for animal_key, track in animal_tracks.items():
        video_id, animal_id = animal_key
        zebra_id = get_zebra_id(animal_id)
        animal_class = get_animal_class(animal_id)
        add(stats_classes, animal_class, 1)

        # Determine dataset assignment based on zebra ID
        dset = zebra_to_set.get(zebra_id, 'train')

        # Sort track by frame_id
        track = sorted(track, key=lambda x: x['frame_id'])

        # Find consecutive sequences of N frames
        for i in range(len(track) - N + 1):
            window = track[i:i + N]

            # Check if frames are consecutive
            frame_ids = [w['frame_id'] for w in window]
            is_consecutive = all(
                frame_ids[j + 1] - frame_ids[j] == 1
                for j in range(len(frame_ids) - 1)
            )

            if not is_consecutive:
                continue

            # Get behavior from last frame
            last_shape = window[-1]['shape']
            last_flags = last_shape.get('flags', {})

            # Check if excluded
            is_excluded = any(
                flag in args_exclude and last_flags.get(flag, False)
                for flag in last_flags
            )
            if is_excluded:
                excluded_sequences += 1
                continue

            # Find active behavior flag
            active_behavior = None
            for flag in last_flags:
                if last_flags[flag] and flag in args_flags:
                    active_behavior = args_flags[flag]
                    add(stats_flags, flag, 1)
                    break

            if active_behavior is None:
                continue

            # Store sequence
            sequence_data = {
                'window': window,
                'video_id': video_id,
                'animal_id': animal_id,
                'zebra_id': zebra_id,
                'frame_ids': frame_ids,
                'behavior': active_behavior
            }
            target_behaviours[active_behavior][dset].append(sequence_data)
            total_sequences += 1

    # Print natural distribution
    print("\n" + "=" * 60)
    print("NATURAL DISTRIBUTION (before augmentation)")
    print("=" * 60)
    print(f"Total valid sequences: {total_sequences}")
    print(f"Excluded sequences: {excluded_sequences}")

    print("\nBehavior Flags found:")
    print(json.dumps(stats_flags, indent=2))

    print("\nSequences per behavior and set:")
    for behavior in target_behaviours:
        print(f"\n  {behavior}:")
        print(f"    train: {len(target_behaviours[behavior]['train'])}")
        print(f"    val: {len(target_behaviours[behavior]['val'])}")
        print(f"    test: {len(target_behaviours[behavior]['test'])}")

    # Calculate target sizes per set (proportional to split)
    total_pct = args.train_percentage + args.val_percentage + args.test_percentage
    target_sizes = {
        'train': int(args.sequences_per_class * args.train_percentage / total_pct),
        'val': int(args.sequences_per_class * args.val_percentage / total_pct),
        'test': int(args.sequences_per_class * args.test_percentage / total_pct)
    }

    print("\n" + "=" * 60)
    print("TARGET SIZES PER SET")
    print("=" * 60)
    print(f"  train: {target_sizes['train']} sequences per class")
    print(f"  val: {target_sizes['val']} sequences per class")
    print(f"  test: {target_sizes['test']} sequences per class")

    # Create output directories
    da = {
        'train': {'classes': [], 'temporal_window': N, 'sequences': []},
        'val': {'classes': [], 'temporal_window': N, 'sequences': []},
        'test': {'classes': [], 'temporal_window': N, 'sequences': []}
    }

    for dset in da:
        try:
            os.makedirs(f"{args.destination_folder}/{dset}/Sequences", exist_ok=True)
        except Exception as e:
            print(f"Error creating directory: {e}")

    # Augmentation types in priority order
    AUGMENTATION_ORDER = ['original', 'flip', 'jitter', 'rotation', 'noise', 'zoom']

    def extract_and_save_sequence(seq_data, dset, aug_type, seq_id, args, rng, augmenter):
        """Extract frames from a sequence, apply augmentation, and save."""
        window = seq_data['window']
        seq_folder = f"Sequences/seq_{seq_id:06d}"
        os.makedirs(f"{args.destination_folder}/{dset}/{seq_folder}", exist_ok=True)

        # Extract all frames first
        raw_frames = []
        for frame_entry in window:
            jdata = frame_entry['jdata']
            shape = frame_entry['shape']

            # Get bounding box
            W = jdata['imageWidth']
            H = jdata['imageHeight']
            x1 = min(max(shape['points'][0][0], 0), W - 1)
            x2 = min(max(shape['points'][1][0], 0), W - 1)
            y1 = min(max(shape['points'][0][1], 0), H - 1)
            y2 = min(max(shape['points'][1][1], 0), H - 1)

            # Random scale factor (same for all frames in original)
            if aug_type == 'original':
                f = (rng.random() * ((1.0 / args.min_size) - (1.0 / args.max_size))) + (1.0 / args.max_size)
            else:
                f = 1.0 / ((args.min_size + args.max_size) / 2)  # Fixed for augmented

            x = int((x1 + x2) / 2)
            y = int((y1 + y2) / 2)
            w = max(int(abs((x2 - x1) * f)), 1)
            h = max(int(abs((y2 - y1) * f)), 1)

            # Make square
            if w > h:
                h = w
            else:
                w = h

            image = loadImage(jdata['frame_folder'] + '/Annotations/' + jdata['imagePath'])
            cropped = scale(crop(image, [x, y, w, h]), [args.width, args.height])
            raw_frames.append(cropped)

        # Apply augmentation consistently to all frames
        augmented_frames = augmenter.augment_sequence(raw_frames, aug_type)

        # Save frames
        frames_list = []
        for n, frame_tensor in enumerate(augmented_frames):
            frame_filename = f"frame_{n}.jpg"
            saveImage(
                f"{args.destination_folder}/{dset}/{seq_folder}/{frame_filename}",
                frame_tensor
            )
            frames_list.append(f"{seq_folder}/{frame_filename}")

        return {
            'frames': frames_list,
            'video_id': seq_data['video_id'],
            'animal_id': seq_data['animal_id'],
            'zebra_id': seq_data['zebra_id'],
            'frame_ids': seq_data['frame_ids'],
            'class': seq_data['behavior'],
            'augmentation': aug_type
        }

    # Generate unknown class sequences if requested
    if args.unknown:
        print("\n" + "=" * 60)
        print("GENERATING UNKNOWN CLASS")
        print("=" * 60)

        # Collect all frames for random sampling
        all_frames = []
        for video_id, frames in all_annotations.items():
            for frame_id, jdata in frames.items():
                all_frames.append(jdata)

        if len(all_frames) > 0:
            for dset in da:
                da[dset]['classes'].append('unknown')
                target_count = target_sizes[dset]

                print(f"\n  Generating {target_count} unknown sequences for {dset}...")

                for i in range(target_count):
                    seq_id = len(da[dset]['sequences'])
                    seq_folder = f"Sequences/seq_{seq_id:06d}"
                    os.makedirs(f"{args.destination_folder}/{dset}/{seq_folder}", exist_ok=True)

                    frames_list = []
                    for n in range(N):
                        frame_data = rng.choice(all_frames)
                        W = frame_data['imageWidth']
                        H = frame_data['imageHeight']

                        # Random crop position
                        x = rng.integers(int(W * 0.8)) + int(0.1 * W)
                        y = rng.integers(int(H * 0.8)) + int(0.1 * H)
                        w = rng.integers(low=int(W * 0.1), high=int(W * 0.5))
                        h = w  # Square crop

                        image = loadImage(
                            frame_data['frame_folder'] + '/Annotations/' + frame_data['imagePath']
                        )
                        cropped = scale(crop(image, [x, y, w, h]), [args.width, args.height])

                        frame_filename = f"frame_{n}.jpg"
                        saveImage(
                            f"{args.destination_folder}/{dset}/{seq_folder}/{frame_filename}",
                            cropped
                        )
                        frames_list.append(f"{seq_folder}/{frame_filename}")

                    sequence_entry = {
                        'frames': frames_list,
                        'video_id': 'random',
                        'animal_id': 'unknown',
                        'zebra_id': 'unknown',
                        'frame_ids': list(range(N)),
                        'class': 'unknown',
                        'augmentation': 'random_crop'
                    }
                    da[dset]['sequences'].append(sequence_entry)

                print(f"    Done: {target_count} sequences")

    # Generate sequences for each behavior class
    print("\n" + "=" * 60)
    print("GENERATING BEHAVIOR SEQUENCES WITH AUGMENTATION")
    print("=" * 60)

    for behavior in target_behaviours:
        print(f"\n{'='*40}")
        print(f"Processing: {behavior}")
        print(f"{'='*40}")

        for dset in ['train', 'val', 'test']:
            if behavior not in da[dset]['classes']:
                da[dset]['classes'].append(behavior)

            available = target_behaviours[behavior][dset]
            target_count = target_sizes[dset]

            print(f"\n  {dset}: {len(available)} natural sequences, target={target_count}")

            if len(available) == 0:
                print(f"    WARNING: No sequences available for {behavior} in {dset}!")
                continue

            generated = 0
            aug_stats = {aug: 0 for aug in AUGMENTATION_ORDER}

            # Generate sequences with augmentation
            for aug_type in AUGMENTATION_ORDER:
                if generated >= target_count:
                    break

                # For each augmentation type, go through all available sequences
                sequences_to_process = list(available)
                rng.shuffle(sequences_to_process)

                for seq_data in sequences_to_process:
                    if generated >= target_count:
                        break

                    seq_id = len(da[dset]['sequences'])

                    try:
                        sequence_entry = extract_and_save_sequence(
                            seq_data, dset, aug_type, seq_id, args, rng, augmenter
                        )
                        da[dset]['sequences'].append(sequence_entry)
                        generated += 1
                        aug_stats[aug_type] += 1
                    except Exception as e:
                        print(f"    Error processing sequence: {e}")
                        continue

            # Report
            print(f"    Generated: {generated}/{target_count}")
            print(f"    Augmentation breakdown:")
            for aug, count in aug_stats.items():
                if count > 0:
                    print(f"      {aug}: {count}")

    # Save annotations JSON
    print("\n" + "=" * 60)
    print("SAVING DATASETS")
    print("=" * 60)

    for dset in da:
        json_path = f"{args.destination_folder}/{dset}/annotations.json"
        with open(json_path, 'w') as f:
            json.dump(da[dset], f, indent=2)
        print(f"  {dset}: {len(da[dset]['sequences'])} sequences -> {json_path}")

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    for dset in da:
        print(f"\n{dset.upper()}:")
        class_counts = defaultdict(int)
        for seq in da[dset]['sequences']:
            class_counts[seq['class']] += 1
        for cls, count in sorted(class_counts.items()):
            print(f"  {cls}: {count}")

    print("\nDone!")


if __name__ == '__main__':
    main()
