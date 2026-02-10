#!/usr/bin/env python3
"""
Spatio-temporal Class Activation Map (CAM) visualization for temporal classifier.

Generates visualizations showing:
1. Spatial heatmaps for each frame in the sequence
2. Temporal importance of each frame
3. Combined visualization with prediction and ground truth
"""
import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image, ImageFont, ImageDraw
from config import config
from temporal_net import temporal_net
from loss import testLoss
from temporal_dataloader import temporalTestLoader


def compute_temporal_cam(net, cam_layer, pred, temporal_window):
    """
    Compute spatio-temporal class activation maps.

    Args:
        net: Network that ran inference
        cam_layer: Layer to compute CAM on (has stored activations)
        pred: Predicted class index
        temporal_window: Number of frames in sequence

    Returns:
        spatial_cams: List of 2D CAMs, one per frame [T, H, W]
        temporal_importance: Importance weight for each frame [T]
    """
    # Get feature maps from the stored output: [C, T', H', W']
    features = cam_layer._parameters['out'][0]  # [C, T', H', W']

    # Get weights for predicted class from FC layer
    fc_weights = net.resnet3d.fc.weight[pred]  # [C]

    # Compute weighted sum across channels
    # features: [C, T', H', W'], weights: [C]
    # Result: [T', H', W']
    cam = torch.einsum('cthw,c->thw', features, fc_weights)

    # Get temporal dimension size
    T_feat = cam.shape[0]

    # Compute per-frame spatial CAMs
    spatial_cams = []
    temporal_importance = []

    for t in range(T_feat):
        frame_cam = cam[t].abs()  # [H', W']
        # Normalize per frame
        if frame_cam.max() > 0:
            frame_cam = frame_cam / frame_cam.max()
        spatial_cams.append(frame_cam.detach().cpu())

        # Temporal importance: mean activation magnitude
        importance = frame_cam.mean().item()
        temporal_importance.append(importance)

    # Normalize temporal importance
    temporal_importance = np.array(temporal_importance)
    if temporal_importance.sum() > 0:
        temporal_importance = temporal_importance / temporal_importance.sum()

    return spatial_cams, temporal_importance


def interpolate_cams_to_frames(spatial_cams, temporal_importance, temporal_window, target_size=(300, 300)):
    """
    Interpolate CAMs from feature map resolution to original frame count and size.

    Args:
        spatial_cams: List of CAMs at feature map resolution
        temporal_importance: Importance per feature map time step
        temporal_window: Original number of input frames
        target_size: Target spatial size (H, W)

    Returns:
        frame_cams: List of CAMs, one per input frame [N, H, W]
        frame_importance: Importance per input frame [N]
    """
    T_feat = len(spatial_cams)
    H, W = target_size

    frame_cams = []
    frame_importance = []

    for t in range(temporal_window):
        # Find corresponding feature time index
        feat_t = int(t * T_feat / temporal_window)
        feat_t = min(feat_t, T_feat - 1)

        # Get and resize CAM
        cam = spatial_cams[feat_t].numpy()
        cam_resized = np.array(Image.fromarray(cam).resize((W, H), Image.BILINEAR))
        frame_cams.append(cam_resized)

        # Interpolate importance
        frame_importance.append(temporal_importance[feat_t])

    # Re-normalize importance
    frame_importance = np.array(frame_importance)
    if frame_importance.sum() > 0:
        frame_importance = frame_importance / frame_importance.sum()

    return frame_cams, frame_importance


ITERATOR = 0


def store_temporal_cam(sequences, frame_cams, frame_importance, folder,
                       detected, groundtruth, names, temporal_window):
    """
    Save spatio-temporal CAM visualization.

    Creates a grid showing:
    - Each frame with its heatmap overlay
    - Temporal importance bar below frames
    - Prediction and ground truth labels

    Args:
        sequences: Input sequence tensor [1, N, 3, H, W]
        frame_cams: List of CAM arrays [N, H, W]
        frame_importance: Importance per frame [N]
        folder: Output folder
        detected: Predicted class index
        groundtruth: Ground truth class index
        names: Class name dictionary
        temporal_window: Number of frames
    """
    global ITERATOR

    # Get input frames
    sequence = sequences[0].cpu().numpy()  # [N, 3, H, W]
    N = sequence.shape[0]
    H, W = sequence.shape[2], sequence.shape[3]

    # Create figure with subplots
    fig_width = 3 * N + 1
    fig_height = 4
    fig, axes = plt.subplots(2, N, figsize=(fig_width, fig_height),
                             gridspec_kw={'height_ratios': [4, 1]})

    if N == 1:
        axes = axes.reshape(2, 1)

    for t in range(N):
        # Get frame image (transpose from CHW to HWC)
        frame = sequence[t].transpose(1, 2, 0)
        frame = np.clip(frame * 255, 0, 255).astype(np.uint8)

        # Get heatmap
        if t < len(frame_cams):
            cam = frame_cams[t]
            heatmap = (cm.jet_r(cam) * 255.0)[..., :3].astype(np.uint8)
            heatmap = np.array(Image.fromarray(heatmap).resize((W, H)))

            # Combine frame and heatmap
            combined = (frame.astype(float) * 0.5 + heatmap.astype(float) * 0.5).astype(np.uint8)
        else:
            combined = frame

        # Plot frame with heatmap
        axes[0, t].imshow(combined)
        axes[0, t].axis('off')

        # Add frame label
        if t == N - 1:
            axes[0, t].set_title(f'Frame t\n(label)', fontsize=8)
        else:
            axes[0, t].set_title(f'Frame t-{N-1-t}', fontsize=8)

        # Plot importance bar
        if t < len(frame_importance):
            importance = frame_importance[t]
            color = cm.YlOrRd(importance / max(frame_importance.max(), 0.01))
            axes[1, t].barh(0, importance, color=color, height=0.8)
            axes[1, t].set_xlim(0, frame_importance.max() * 1.2)
            axes[1, t].set_ylim(-0.5, 0.5)
            axes[1, t].text(importance / 2, 0, f'{importance:.2f}',
                           ha='center', va='center', fontsize=7)
        axes[1, t].axis('off')

    # Add title with prediction info
    gt_name = names.get(groundtruth[0].item(), str(groundtruth[0].item()))
    pred_name = names.get(detected[0].item(), str(detected[0].item()))
    correct = "CORRECT" if gt_name == pred_name else "WRONG"

    fig.suptitle(
        f'Test #{ITERATOR:06d} | Prediction: {pred_name} | Ground Truth: {gt_name} | {correct}',
        fontsize=10,
        y=0.98
    )

    plt.tight_layout()

    # Save figure
    filename = os.path.join(folder, f'temporal_cam_{ITERATOR:06d}.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

    ITERATOR += 1


def test_with_cam(model, device, test_loader, Loss, cam_layer, args):
    """
    Run test with CAM visualization.

    Args:
        model: Trained model
        device: Torch device
        test_loader: Test data loader
        Loss: Loss function
        cam_layer: Layer to compute CAM on
        args: Arguments including output folder
    """
    model.eval()
    test_loss = 0
    correct = 0

    # Build reverse class map
    reverse_class_map = {}
    for cl in test_loader.dataset.classes:
        reverse_class_map[test_loader.dataset.classes[cl]] = cl

    # Get temporal window
    temporal_window = getattr(args, 'temporal_window', 5)

    # Statistics
    class_indices = torch.tensor(
        range(len(test_loader.dataset.classes)),
        device=device
    )
    per_class = torch.zeros(len(test_loader.dataset.classes), device=device)
    per_class_total = torch.zeros(len(test_loader.dataset.classes), device=device)
    cor_matrix = torch.zeros(
        (len(test_loader.dataset.classes), len(test_loader.dataset.classes)),
        device=device
    )

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device), target.to(device)

            # Forward pass
            output = model(data)

            # Compute loss
            test_loss += Loss(output, target).item()

            # Get predictions
            classes = output.argmax(dim=1)

            # Compute CAM
            spatial_cams, temporal_importance = compute_temporal_cam(
                model, cam_layer, classes[0], temporal_window
            )

            # Interpolate to frame resolution
            frame_cams, frame_importance = interpolate_cams_to_frames(
                spatial_cams, temporal_importance, temporal_window, (300, 300)
            )

            # Store visualization
            store_temporal_cam(
                data, frame_cams, frame_importance, args.heat_map_folder,
                classes, target, reverse_class_map, temporal_window
            )

            # Statistics
            good = (classes == target)
            truth_mapping = (target.unsqueeze(0) == class_indices.unsqueeze(1))
            class_mapping = (classes.unsqueeze(0) == class_indices.unsqueeze(1))
            class_matrix = truth_mapping * good.unsqueeze(0)

            correct += good.sum()
            per_class += class_matrix.sum(dim=1)
            per_class_total += truth_mapping.sum(dim=1)
            cor_matrix += ((truth_mapping.unsqueeze(1) * class_mapping.unsqueeze(0)).sum(dim=2))

            if batch_idx % 100 == 0:
                print(f'Processed {batch_idx}/{len(test_loader)} batches')

    # Final statistics
    test_loss = test_loss / len(test_loader.dataset)
    correct = correct / len(test_loader.dataset)
    per_class = per_class / per_class_total
    cor_matrix = (cor_matrix / per_class_total.unsqueeze(1)).cpu()

    print(f'\nTest set: Average loss: {test_loss:.4f}')
    print(f'Accuracy: {correct:.4f}')

    print('\nClass    \tAbs. Accuracy\tChance\t\tRelative Performance')
    for c in test_loader.dataset.classes:
        cn = test_loader.dataset.classes[c]
        accuracy = per_class[cn]
        chance = per_class_total[cn] / len(test_loader.dataset)
        imp = accuracy / chance if chance > 0 else 0
        print(f'{cn} {c}:\t{accuracy * 100:.1f} %\t\t{chance * 100:.1f} %\t\t{imp:.2f}')

    print('\nClass correlation matrix - rows: ground truth, cols: detection')
    row_index = torch.cat((0 / torch.zeros((1)), class_indices.cpu().float()), 0)
    pretty = torch.cat(
        (row_index.unsqueeze(1),
         torch.cat((class_indices.cpu().float().unsqueeze(0), cor_matrix), 0)),
        1
    )
    torch.set_printoptions(precision=2)
    print(repr(pretty))
    torch.set_printoptions(profile='default')


def main():
    parser = argparse.ArgumentParser(
        description='Temporal Classifier Heatmap Test'
    )
    parser.add_argument(
        '--test-batch-size',
        type=int,
        default=1,
        metavar='N',
        help='Input batch size for testing (default: 1)'
    )
    parser.add_argument(
        '--testdata',
        type=str,
        default='test',
        help='Path to test dataset (default: test)'
    )
    parser.add_argument(
        '--temporal-window',
        type=int,
        default=5,
        metavar='N',
        help='Number of frames in temporal window (default: 5)'
    )
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        default=False,
        help='Disables CUDA'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=1,
        metavar='S',
        help='Random seed (default: 1)'
    )
    parser.add_argument(
        'load_model',
        help='Path to trained model weights'
    )
    parser.add_argument(
        'heat_map_folder',
        help='Folder to store heatmap images'
    )

    args = parser.parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()

    torch.manual_seed(args.seed)

    if use_cuda:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Create output folder
    os.makedirs(args.heat_map_folder, exist_ok=True)

    # Batch size must be 1 for CAM
    args.batch_size = 1

    # Config
    cfg = config(args)

    # Load test data
    test_loader = temporalTestLoader(cfg, args)

    # Load model
    weights = torch.load(args.load_model, map_location=device)
    model = temporal_net(cfg, args, classes=None, state_dict=weights).to(device)

    # Get CAM layer and register hook
    cam_layer = model.get_cam_layer()

    def store_feature_map(self, _, output):
        self._parameters['out'] = output

    cam_layer.register_forward_hook(store_feature_map)

    # Loss function
    test_loss = testLoss(cfg, args)

    # Run test with CAM
    test_with_cam(model, device, test_loader, test_loss, cam_layer, args)

    print("\nDone!")


if __name__ == '__main__':
    main()
