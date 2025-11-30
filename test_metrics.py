"""
Quick test untuk memvalidasi perhitungan metrics
"""

import numpy as np
from app.services import SegmentationService

# Create dummy service instance (tanpa model, hanya untuk test metrics)
class DummyService:
    def __init__(self):
        self.num_classes = 2

    def calculate_metrics(self, predicted_mask, ground_truth_mask):
        """Copy dari SegmentationService untuk testing"""
        pred_flat = predicted_mask.flatten()
        gt_flat = ground_truth_mask.flatten()

        per_class_metrics = {}
        iou_list = []

        for class_id in range(self.num_classes):
            pred_class = (pred_flat == class_id)
            gt_class = (gt_flat == class_id)

            intersection = np.logical_and(pred_class, gt_class).sum()
            union = np.logical_or(pred_class, gt_class).sum()

            iou = intersection / union if union > 0 else 0.0
            iou_list.append(iou)

            total_class_pixels = gt_class.sum()
            if total_class_pixels > 0:
                class_accuracy = intersection / total_class_pixels
            else:
                class_accuracy = 0.0

            per_class_metrics[f'class_{class_id}'] = {
                'iou': float(iou),
                'class_accuracy': float(class_accuracy),
                'total_pixels': int(total_class_pixels)
            }

        mean_iou = float(np.mean(iou_list))

        correct_pixels = (pred_flat == gt_flat).sum()
        total_pixels = len(pred_flat)
        pixel_accuracy = float(correct_pixels / total_pixels)

        return {
            'per_class': per_class_metrics,
            'mean_iou': mean_iou,
            'pixel_accuracy': pixel_accuracy,
            'total_pixels': int(total_pixels),
            'correct_pixels': int(correct_pixels)
        }


def test_perfect_prediction():
    """Test case: Perfect prediction (100% accuracy)"""
    print("Test 1: Perfect Prediction")
    print("-" * 50)

    # Create identical masks
    gt_mask = np.array([
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [1, 1, 0, 0],
        [1, 1, 0, 0]
    ])
    pred_mask = gt_mask.copy()

    service = DummyService()
    metrics = service.calculate_metrics(pred_mask, gt_mask)

    print(f"Mean IoU: {metrics['mean_iou']:.4f} (Expected: 1.0000)")
    print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f} (Expected: 1.0000)")
    print(f"Class 0 IoU: {metrics['per_class']['class_0']['iou']:.4f} (Expected: 1.0000)")
    print(f"Class 1 IoU: {metrics['per_class']['class_1']['iou']:.4f} (Expected: 1.0000)")
    print()


def test_half_correct():
    """Test case: 50% correct prediction"""
    print("Test 2: Half Correct Prediction")
    print("-" * 50)

    # Ground truth: half background (0), half disease (1)
    gt_mask = np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [1, 1, 1, 1]
    ])

    # Prediction: correct top half, wrong bottom half
    pred_mask = np.array([
        [0, 0, 0, 0],  # Correct
        [0, 0, 0, 0],  # Correct
        [0, 0, 0, 0],  # Wrong (should be 1)
        [0, 0, 0, 0]   # Wrong (should be 1)
    ])

    service = DummyService()
    metrics = service.calculate_metrics(pred_mask, gt_mask)

    print(f"Mean IoU: {metrics['mean_iou']:.4f}")
    print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f} (Expected: 0.5000)")
    print(f"Class 0 IoU: {metrics['per_class']['class_0']['iou']:.4f} (Expected: 0.5000)")
    print(f"Class 1 IoU: {metrics['per_class']['class_1']['iou']:.4f} (Expected: 0.0000)")
    print(f"Correct pixels: {metrics['correct_pixels']}/{metrics['total_pixels']}")
    print()


def test_realistic_scenario():
    """Test case: Realistic scenario"""
    print("Test 3: Realistic Scenario (80% accuracy)")
    print("-" * 50)

    # Create realistic masks (100x100)
    np.random.seed(42)
    gt_mask = np.random.randint(0, 2, size=(100, 100))

    # Create prediction with 80% accuracy
    pred_mask = gt_mask.copy()
    # Randomly flip 20% of pixels
    flip_indices = np.random.choice(10000, size=2000, replace=False)
    pred_mask.flat[flip_indices] = 1 - pred_mask.flat[flip_indices]

    service = DummyService()
    metrics = service.calculate_metrics(pred_mask, gt_mask)

    print(f"Mean IoU: {metrics['mean_iou']:.4f}")
    print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f} (Expected: ~0.8000)")
    print(f"Class 0 IoU: {metrics['per_class']['class_0']['iou']:.4f}")
    print(f"Class 1 IoU: {metrics['per_class']['class_1']['iou']:.4f}")
    print(f"Correct pixels: {metrics['correct_pixels']}/{metrics['total_pixels']}")
    print()


if __name__ == '__main__':
    print("="*50)
    print("METRICS CALCULATION VALIDATION")
    print("="*50)
    print()

    test_perfect_prediction()
    test_half_correct()
    test_realistic_scenario()

    print("="*50)
    print("VALIDATION COMPLETE")
    print("="*50)
    print("\nJika semua test menunjukkan nilai yang diharapkan,")
    print("maka perhitungan metrics sudah benar!")
