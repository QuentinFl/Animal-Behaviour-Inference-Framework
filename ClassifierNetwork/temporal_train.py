#!/usr/bin/env python3
"""
Training script for temporal behavior classifier.

Trains a 3D CNN on sequences of N consecutive frames to classify
animal behavior based on temporal context.
"""
import argparse
import os
import torch
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from config import config
from temporal_net import temporal_net
from loss import trainLoss, testLoss
from temporal_dataloader import temporalTrainLoader, temporalTestLoader
from solver import solver


def train(args, model, device, train_loader, optimizer, Loss, epoch):
    """
    Train for one epoch.

    Args:
        args: Training arguments
        model: Neural network model
        device: Torch device
        train_loader: Training data loader
        optimizer: Optimizer
        Loss: Loss function
        epoch: Current epoch number
    """
    model.train()
    count = 0
    total_loss = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        output = model(data)
        loss = Loss(output, target)
        loss.backward()
        optimizer.step()

        count += len(data)
        total_loss += loss.item() * len(data)

        if hasattr(args, 'csvlog') and args.log_csv != "":
            args.csvlog(
                (epoch - 1) * len(train_loader.dataset) + count,
                loss.item(),
                None
            )

        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch,
                batch_idx * len(data),
                len(train_loader.dataset),
                100. * batch_idx / len(train_loader),
                loss.item()
            ))
            if args.dry_run:
                break

    avg_loss = total_loss / count if count > 0 else 0
    print(f'Train Epoch: {epoch} Average Loss: {avg_loss:.6f}')
    return avg_loss


def test(model, device, test_loader, Loss):
    """
    Evaluate model on test set.

    Args:
        model: Neural network model
        device: Torch device
        test_loader: Test data loader
        Loss: Loss function

    Returns:
        Average test loss
    """
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += Loss(output, target).item()

            # Calculate accuracy
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        test_loss,
        correct,
        len(test_loader.dataset),
        accuracy
    ))

    return test_loss


def main():
    parser = argparse.ArgumentParser(
        description='Temporal Behavior Classifier Training'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        metavar='N',
        help='Input batch size for training (default: 16)'
    )
    parser.add_argument(
        '--test-batch-size',
        type=int,
        default=32,
        metavar='N',
        help='Input batch size for testing (default: 32)'
    )
    parser.add_argument(
        '--traindata',
        type=str,
        default='train',
        help='Path to train dataset (default: train)'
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
        '--epochs',
        type=int,
        default=60,
        metavar='E',
        help='Number of epochs to train (default: 60)'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        metavar='LR',
        help='Learning rate (default: 0.001 for Adam)'
    )
    parser.add_argument(
        '--gamma',
        type=float,
        default=0.9,
        metavar='M',
        help='Learning rate step gamma (default: 0.9)'
    )
    parser.add_argument(
        '--scheduler',
        type=str,
        default='step',
        choices=['step', 'cosine'],
        help='Learning rate scheduler (default: step)'
    )
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        default=False,
        help='Disables CUDA training'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        default=False,
        help='Quickly check a single pass'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=1,
        metavar='S',
        help='Random seed (default: 1)'
    )
    parser.add_argument(
        '--log-interval',
        type=int,
        default=10,
        metavar='I',
        help='How many batches to wait before logging training status'
    )
    parser.add_argument(
        '--load-model',
        default="",
        help='Path to pretrained weights to load'
    )
    parser.add_argument(
        '--log-csv',
        default="",
        help='Log train and test values into CSV file'
    )
    parser.add_argument(
        '--save-model-directory',
        default="snapshots/",
        help='Folder for saving model checkpoints (default: snapshots/)'
    )
    parser.add_argument(
        '--pretrained',
        action='store_true',
        default=False,
        help='Use pretrained weights (if available)'
    )

    args = parser.parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()

    torch.manual_seed(args.seed)

    if use_cuda:
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    print(f"Temporal window: {args.temporal_window} frames")

    # Create config
    cfg = config(args)

    # Create data loaders
    train_loader = temporalTrainLoader(cfg, args)
    test_loader = temporalTestLoader(cfg, args)

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Classes: {train_loader.dataset.classes}")

    # Create model
    model = temporal_net(
        cfg,
        args,
        classes=train_loader.dataset.classes
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Load pretrained weights if specified
    if args.load_model != "":
        print(f"Loading weights from {args.load_model}")
        model.load_state_dict(torch.load(args.load_model), strict=False)

    # Create loss functions
    train_loss = trainLoss(cfg, args)
    test_loss = testLoss(cfg, args)

    # Create optimizer
    optimizer = solver(model.parameters(), cfg, args)

    # Create learning rate scheduler
    if args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)

    # CSV logging
    if args.log_csv != "":
        from csvlog import csvlog
        args.csvlog = csvlog(args.log_csv)

    # Create save directory
    if args.save_model_directory != "":
        os.makedirs(args.save_model_directory, exist_ok=True)

    # Training loop
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, train_loss, epoch)
        tloss = test(model, device, test_loader, test_loss)

        if args.log_csv != "":
            args.csvlog(epoch * len(train_loader.dataset), None, tloss)

        scheduler.step()

        # Save checkpoint
        if args.save_model_directory != "":
            checkpoint_path = os.path.join(
                args.save_model_directory,
                f"epoch{epoch:03d}.pt"
            )
            torch.save(model.state_dict(), checkpoint_path)

            # Save best model
            if tloss < best_loss:
                best_loss = tloss
                best_path = os.path.join(args.save_model_directory, "best.pt")
                torch.save(model.state_dict(), best_path)
                print(f"Saved best model with loss {best_loss:.4f}")

    print("Training completed!")
    print(f"Best test loss: {best_loss:.4f}")


if __name__ == '__main__':
    main()
