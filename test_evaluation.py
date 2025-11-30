"""
Script untuk testing dan evaluasi model
Menggunakan test dataset untuk menghitung metrics yang sesuai dengan training
"""

import torch
import numpy as np
from PIL import Image
import os
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from app.models import SegFormer
from app.services import SegmentationService


def load_test_dataset(test_img_dir, test_mask_dir, transform):
    """Load test dataset"""
    image_files = sorted([f for f in os.listdir(test_img_dir) if f.endswith(('.jpg', '.png'))])

    dataset = []
    for img_file in image_files:
        img_path = os.path.join(test_img_dir, img_file)
        mask_file = os.path.splitext(img_file)[0] + '.png'
        mask_path = os.path.join(test_mask_dir, mask_file)

        if os.path.exists(mask_path):
            dataset.append((img_path, mask_path))

    return dataset


def evaluate_model(model_path, test_img_dir, test_mask_dir, variant='B5', device=None):
    """
    Evaluasi model pada test dataset

    Args:
        model_path: Path ke model .pth
        test_img_dir: Directory test images
        test_mask_dir: Directory test masks
        variant: Model variant (B0, B3, B5)
        device: Device untuk inference
    """
    # Setup device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {device}")

    # Initialize service
    print(f"Loading model from {model_path}")
    service = SegmentationService(
        model_path=model_path,
        variant=variant,
        num_classes=2,
        device=device
    )

    # Load test dataset
    print(f"\nLoading test dataset from:")
    print(f"  Images: {test_img_dir}")
    print(f"  Masks: {test_mask_dir}")

    transform = A.Compose([
        A.Resize(height=256, width=256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    test_data = load_test_dataset(test_img_dir, test_mask_dir, transform)
    print(f"Found {len(test_data)} test samples\n")

    # Evaluate
    all_ious = []
    all_pixel_accuracies = []
    per_class_ious = {0: [], 1: []}

    print("Evaluating...")
    for img_path, mask_path in tqdm(test_data):
        # Load ground truth mask
        gt_mask = np.array(Image.open(mask_path).convert('L'))
        # Map value 38 to class 1
        gt_mask[gt_mask == 38] = 1

        # Predict
        result = service.predict(img_path)
        pred_mask = result['mask']

        # Calculate metrics
        metrics = service.calculate_metrics(pred_mask, gt_mask)

        all_ious.append(metrics['mean_iou'])
        all_pixel_accuracies.append(metrics['pixel_accuracy'])

        # Per-class IoU
        for class_id in range(2):
            per_class_ious[class_id].append(metrics['per_class'][f'class_{class_id}']['iou'])

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)

    print(f"\nOverall Metrics:")
    print(f"  Mean IoU (MIoU):      {np.mean(all_ious):.4f} ({np.mean(all_ious)*100:.2f}%)")
    print(f"  Pixel Accuracy (PA):  {np.mean(all_pixel_accuracies):.4f} ({np.mean(all_pixel_accuracies)*100:.2f}%)")

    print(f"\nPer-Class IoU:")
    for class_id in range(2):
        class_name = "Background" if class_id == 0 else "Disease"
        print(f"  Class {class_id} ({class_name}): {np.mean(per_class_ious[class_id]):.4f} ({np.mean(per_class_ious[class_id])*100:.2f}%)")

    print(f"\nStandard Deviation:")
    print(f"  MIoU std:  {np.std(all_ious):.4f}")
    print(f"  PA std:    {np.std(all_pixel_accuracies):.4f}")

    print("\n" + "="*60)

    return {
        'mean_iou': float(np.mean(all_ious)),
        'pixel_accuracy': float(np.mean(all_pixel_accuracies)),
        'per_class_iou': {k: float(np.mean(v)) for k, v in per_class_ious.items()},
        'std_iou': float(np.std(all_ious)),
        'std_pa': float(np.std(all_pixel_accuracies))
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate SegFormer model')
    parser.add_argument('--model', type=str, required=True, help='Path to model .pth file')
    parser.add_argument('--test-images', type=str, required=True, help='Path to test images directory')
    parser.add_argument('--test-masks', type=str, required=True, help='Path to test masks directory')
    parser.add_argument('--variant', type=str, default='B5', choices=['B0', 'B3', 'B5'], help='Model variant')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'], help='Device to use')

    args = parser.parse_args()

    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    # Evaluate
    results = evaluate_model(
        model_path=args.model,
        test_img_dir=args.test_images,
        test_mask_dir=args.test_masks,
        variant=args.variant,
        device=device
    )
