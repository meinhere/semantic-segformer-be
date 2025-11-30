"""
Segmentation Service
Service untuk melakukan prediksi segmentasi menggunakan model SegFormer
"""

import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision import transforms
import cv2
import os

from app.models import SegFormer


class SegmentationService:
    """Service untuk prediksi segmentasi"""

    def __init__(self, model_path, variant='B5', num_classes=2, device=None):
        """
        Initialize segmentation service

        Args:
            model_path: Path ke file model (.pth)
            variant: Variant model SegFormer (B0, B3, B5)
            num_classes: Jumlah class segmentasi
            device: Device untuk inference (cuda/cpu)
        """
        self.variant = variant
        self.num_classes = num_classes
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Image preprocessing parameters
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.input_size = (256, 256)

        # Load model
        self.model = self._load_model(model_path)

    def _load_model(self, model_path):
        """Load model dari file"""
        model = SegFormer(num_classes=self.num_classes, variant=self.variant, drop_rate=0.1)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model = model.to(self.device)
        model.eval()
        return model

    def preprocess_image(self, image):
        """
        Preprocess image untuk inference

        Args:
            image: PIL Image atau numpy array

        Returns:
            Preprocessed tensor
        """
        # Convert to PIL Image if numpy array
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # Store original size
        original_size = image.size  # (width, height)

        # Resize
        image = image.resize(self.input_size[::-1])  # PIL uses (width, height)

        # Convert to tensor and normalize
        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)

        return image_tensor, original_size

    def predict(self, image):
        """
        Melakukan prediksi segmentasi

        Args:
            image: PIL Image atau path ke file image

        Returns:
            dict: {
                'mask': numpy array of predicted mask,
                'confidence': numpy array of confidence scores,
                'original_size': tuple of (width, height)
            }
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')

        # Preprocess
        image_tensor, original_size = self.preprocess_image(image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)  # Add batch dimension

        # Predict
        with torch.no_grad():
            output = self.model(image_tensor)

        # Get probabilities
        probs = torch.softmax(output, dim=1)

        # Get predicted mask
        predicted_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

        # Get confidence scores
        confidence = probs.max(dim=1)[0].squeeze(0).cpu().numpy()

        # Resize back to original size
        predicted_mask = cv2.resize(
            predicted_mask.astype(np.uint8),
            original_size,
            interpolation=cv2.INTER_NEAREST
        )

        confidence = cv2.resize(
            confidence,
            original_size,
            interpolation=cv2.INTER_LINEAR
        )

        return {
            'mask': predicted_mask,
            'confidence': confidence,
            'original_size': original_size
        }

    def create_visualization(self, image, mask, alpha=0.5, color_map=None):
        """
        Membuat visualisasi overlay mask pada image

        Args:
            image: PIL Image atau numpy array
            mask: numpy array of predicted mask
            alpha: transparency untuk overlay
            color_map: dict mapping class to RGB color

        Returns:
            numpy array of visualization
        """
        # Convert to numpy array if PIL Image
        if isinstance(image, Image.Image):
            image = np.array(image)

        # Create colored mask
        if color_map is None:
            # Default color map: 0=black (background), 1=red (foreground/disease)
            color_map = {
                0: [0, 0, 0],      # Background: black
                1: [255, 0, 0]     # Disease: red
            }

        colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for class_id, color in color_map.items():
            colored_mask[mask == class_id] = color

        # Overlay
        overlay = cv2.addWeighted(image, 1-alpha, colored_mask, alpha, 0)

        return overlay

    def create_binary_mask_image(self, mask):
        """
        Membuat binary mask image (white foreground, black background)

        Args:
            mask: numpy array of predicted mask

        Returns:
            numpy array of binary mask image
        """
        binary_mask = np.zeros_like(mask, dtype=np.uint8)
        binary_mask[mask > 0] = 255
        return binary_mask

    def calculate_metrics(self, predicted_mask, ground_truth_mask):
        """
        Menghitung metrics untuk evaluasi (sesuai dengan training metrics)

        Args:
            predicted_mask: numpy array of predicted mask
            ground_truth_mask: numpy array of ground truth mask

        Returns:
            dict of metrics
        """
        # Flatten arrays
        pred_flat = predicted_mask.flatten()
        gt_flat = ground_truth_mask.flatten()

        # Calculate per-class metrics
        per_class_metrics = {}
        iou_list = []

        for class_id in range(self.num_classes):
            pred_class = (pred_flat == class_id)
            gt_class = (gt_flat == class_id)

            # Intersection and Union for IoU
            intersection = np.logical_and(pred_class, gt_class).sum()
            union = np.logical_or(pred_class, gt_class).sum()

            # IoU (Jaccard Index)
            iou = intersection / union if union > 0 else 0.0
            iou_list.append(iou)

            # Per-class accuracy (dari pixel class tersebut, berapa yang benar)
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

        # Mean IoU (rata-rata IoU dari semua class)
        mean_iou = float(np.mean(iou_list))

        # Pixel Accuracy (PA) - global accuracy
        # Total pixel yang prediksinya benar dibagi total pixel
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
