"""
Segmentation Routes
API endpoints untuk semantic segmentation
"""

from flask import Blueprint, request, jsonify, send_file
from werkzeug.exceptions import BadRequest
import os
from PIL import Image
import numpy as np

from app.services import SegmentationService
from app.utils import save_uploaded_file, save_image, encode_image_to_base64, cleanup_file


# Create blueprint
segmentation_bp = Blueprint('segmentation', __name__, url_prefix='/api/segmentation')

# Global variable untuk service (akan diinisialisasi di app.py)
segmentation_service = None
# Dictionary untuk menyimpan multiple models
model_cache = {}


def init_service(service):
    """Initialize segmentation service"""
    global segmentation_service
    segmentation_service = service


def get_or_load_model(variant='B5', device=None):
    """
    Get model from cache or load new model

    Args:
        variant: Model variant (B0, B1, B2, B3, B4, B5)
        device: Device untuk inference

    Returns:
        SegmentationService instance
    """
    from config import Config
    import torch

    # Validate variant
    valid_variants = ['B0', 'B1', 'B2', 'B3', 'B4', 'B5']
    if variant not in valid_variants:
        raise ValueError(f"Invalid variant: {variant}. Must be one of {valid_variants}")

    # Use default service if variant matches
    if segmentation_service and segmentation_service.variant == variant:
        return segmentation_service

    # Check cache
    if variant in model_cache:
        return model_cache[variant]

    # Determine device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Construct model path
    model_path = os.path.join(Config.MODEL_FOLDER, f'segformer_{variant}_final.pth')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load new model
    service = SegmentationService(
        model_path=model_path,
        variant=variant,
        num_classes=Config.NUM_CLASSES,
        device=device
    )

    # Cache the model
    model_cache[variant] = service

    return service


@segmentation_bp.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint untuk prediksi segmentasi

    Request:
        - file: Image file (multipart/form-data)
        - variant: Model variant 'B0' | 'B1' | 'B2' | 'B3' | 'B4' | 'B5' (optional, default: 'B5')
        - ground_truth: Ground truth mask file (optional, untuk menghitung MIoU dan PA)
        - visualization: 'mask' | 'overlay' | 'both' (optional, default: 'mask')

    Response (JSON):
        {
            "success": true,
            "data": {
                "model_variant": "B5",
                "mask_base64": "...",
                "overlay_base64": "...",
                "original_size": [width, height],
                "predictions": {
                    "disease_pixels": int,
                    "total_pixels": int,
                    "disease_percentage": float
                },
                "confidence_metrics": {
                    "mean_confidence": float,
                    "min_confidence": float,
                    "max_confidence": float,
                    "std_confidence": float
                },
                "evaluation_metrics": {  // Only if ground_truth provided
                    "mean_iou": float,
                    "pixel_accuracy": float,
                    "per_class": {...}
                }
            }
        }
    """
    # Check if file is present
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No file provided'
        }), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'Empty filename'
        }), 400

    # Get optional parameters
    variant = request.form.get('variant', 'B5').upper()
    visualization = request.form.get('visualization', 'mask')
    has_ground_truth = 'ground_truth' in request.files

    try:
        # Load model (from cache or new)
        try:
            service = get_or_load_model(variant=variant)
        except (ValueError, FileNotFoundError) as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 400
        # Save uploaded file
        from config import Config
        filepath = save_uploaded_file(file, Config.UPLOAD_FOLDER)

        if filepath is None:
            return jsonify({
                'success': False,
                'error': 'Invalid file type. Allowed types: png, jpg, jpeg'
            }), 400

        # Load image
        image = Image.open(filepath).convert('RGB')
        image_array = np.array(image)

        # Predict using selected model
        result = service.predict(image)
        mask = result['mask']
        confidence = result['confidence']
        original_size = result['original_size']

        # Calculate statistics
        total_pixels = mask.size
        disease_pixels = np.sum(mask > 0)
        disease_percentage = (disease_pixels / total_pixels) * 100

        # Calculate confidence metrics
        confidence_metrics = {
            'mean_confidence': float(np.mean(confidence)),
            'min_confidence': float(np.min(confidence)),
            'max_confidence': float(np.max(confidence)),
            'std_confidence': float(np.std(confidence))
        }

        # Prepare response data
        response_data = {
            'model_variant': variant,
            'original_size': list(original_size),
            'predictions': {
                'disease_pixels': int(disease_pixels),
                'total_pixels': int(total_pixels),
                'disease_percentage': float(disease_percentage)
            },
            'confidence_metrics': confidence_metrics
        }

        # If ground truth is provided, calculate evaluation metrics
        if has_ground_truth:
            gt_file = request.files['ground_truth']
            gt_path = save_uploaded_file(gt_file, Config.UPLOAD_FOLDER)

            if gt_path:
                try:
                    # Load ground truth mask
                    gt_mask = np.array(Image.open(gt_path).convert('L'))
                    # Map value 38 to class 1 (if exists)
                    gt_mask[gt_mask == 38] = 1

                    # Calculate metrics
                    metrics = service.calculate_metrics(mask, gt_mask)
                    response_data['evaluation_metrics'] = metrics

                except Exception as e:
                    response_data['evaluation_metrics'] = {
                        'error': f'Failed to calculate metrics: {str(e)}'
                    }
                finally:
                    cleanup_file(gt_path)

        # Create visualizations
        if visualization in ['mask', 'both']:
            binary_mask = service.create_binary_mask_image(mask)
            response_data['mask_base64'] = encode_image_to_base64(binary_mask)

            # Save mask image
            mask_filename = f"mask_{variant}_{os.path.basename(filepath)}"
            mask_path = os.path.join(Config.OUTPUT_FOLDER, mask_filename)
            save_image(binary_mask, mask_path)

        if visualization in ['overlay', 'both']:
            overlay = service.create_visualization(image_array, mask, alpha=0.5)
            response_data['overlay_base64'] = encode_image_to_base64(overlay)

            # Save overlay image
            overlay_filename = f"overlay_{variant}_{os.path.basename(filepath)}"
            overlay_path = os.path.join(Config.OUTPUT_FOLDER, overlay_filename)
            save_image(overlay, overlay_path)

        # Cleanup uploaded file
        cleanup_file(filepath)

        return jsonify({
            'success': True,
            'data': response_data
        })

    except Exception as e:
        # Cleanup on error
        if 'filepath' in locals():
            cleanup_file(filepath)

        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@segmentation_bp.route('/predict-batch', methods=['POST'])
def predict_batch():
    """
    Endpoint untuk batch prediction (multiple images)

    Request:
        - files: Multiple image files (multipart/form-data)
        - variant: Model variant 'B0' | 'B1' | 'B2' | 'B3' | 'B4' | 'B5' (optional, default: 'B5')

    Response (JSON):
        {
            "success": true,
            "data": {
                "model_variant": "B5",
                "results": [
                    {
                        "filename": "...",
                        "mask_base64": "...",
                        "predictions": {...}
                    },
                    ...
                ]
            }
        }
    """
    # Check if files are present
    if 'files' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No files provided'
        }), 400

    files = request.files.getlist('files')

    if len(files) == 0:
        return jsonify({
            'success': False,
            'error': 'No files provided'
        }), 400

    # Get optional parameters
    variant = request.form.get('variant', 'B5').upper()

    results = []

    try:
        # Load model (from cache or new)
        try:
            service = get_or_load_model(variant=variant)
        except (ValueError, FileNotFoundError) as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 400

        from config import Config

        for file in files:
            if file.filename == '':
                continue

            # Save uploaded file
            filepath = save_uploaded_file(file, Config.UPLOAD_FOLDER)

            if filepath is None:
                results.append({
                    'filename': file.filename,
                    'success': False,
                    'error': 'Invalid file type'
                })
                continue

            try:
                # Load image
                image = Image.open(filepath).convert('RGB')

                # Predict using selected model
                result = service.predict(image)
                mask = result['mask']

                # Calculate statistics
                total_pixels = mask.size
                disease_pixels = np.sum(mask > 0)
                disease_percentage = (disease_pixels / total_pixels) * 100

                # Create binary mask
                binary_mask = service.create_binary_mask_image(mask)

                results.append({
                    'filename': file.filename,
                    'success': True,
                    'mask_base64': encode_image_to_base64(binary_mask),
                    'predictions': {
                        'disease_pixels': int(disease_pixels),
                        'total_pixels': int(total_pixels),
                        'disease_percentage': float(disease_percentage)
                    }
                })

            except Exception as e:
                results.append({
                    'filename': file.filename,
                    'success': False,
                    'error': str(e)
                })

            finally:
                # Cleanup uploaded file
                cleanup_file(filepath)

        return jsonify({
            'success': True,
            'data': {
                'model_variant': variant,
                'results': results,
                'total_processed': len(results)
            }
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@segmentation_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint

    Response:
        {
            "success": true,
            "service": "segmentation",
            "status": "ready" | "not_ready"
        }
    """
    status = "ready" if segmentation_service is not None else "not_ready"

    return jsonify({
        'success': True,
        'service': 'segmentation',
        'status': status
    })


@segmentation_bp.route('/model-info', methods=['GET'])
def model_info():
    """
    Get model information

    Response:
        {
            "success": true,
            "data": {
                "variant": "B5",
                "num_classes": 2,
                "input_size": [256, 256],
                "device": "cuda" | "cpu"
            }
        }
    """
    if segmentation_service is None:
        return jsonify({
            'success': False,
            'error': 'Segmentation service not initialized'
        }), 500

    return jsonify({
        'success': True,
        'data': {
            'variant': segmentation_service.variant,
            'num_classes': segmentation_service.num_classes,
            'input_size': list(segmentation_service.input_size),
            'device': str(segmentation_service.device)
        }
    })


@segmentation_bp.route('/evaluate', methods=['POST'])
def evaluate():
    """
    Endpoint untuk evaluasi dengan ground truth mask

    Request:
        - image: Image file (multipart/form-data)
        - mask: Ground truth mask file (multipart/form-data)
        - variant: Model variant 'B0' | 'B1' | 'B2' | 'B3' | 'B4' | 'B5' (optional, default: 'B5')
        - return_mask: true | false (optional, default: true)

    Response (JSON):
        {
            "success": true,
            "data": {
                "model_variant": "B5",
                "metrics": {
                    "mean_iou": float,
                    "pixel_accuracy": float,
                    "per_class": {
                        "class_0": {"iou": float, "class_accuracy": float},
                        "class_1": {"iou": float, "class_accuracy": float}
                    }
                },
                "predictions": {
                    "disease_pixels": int,
                    "total_pixels": int,
                    "disease_percentage": float
                },
                "mask_base64": "..." (optional)
            }
        }
    """
    # Check if files are present
    if 'image' not in request.files or 'mask' not in request.files:
        return jsonify({
            'success': False,
            'error': 'Both image and mask files are required'
        }), 400

    image_file = request.files['image']
    mask_file = request.files['mask']

    if image_file.filename == '' or mask_file.filename == '':
        return jsonify({
            'success': False,
            'error': 'Empty filename'
        }), 400

    # Optional parameters
    variant = request.form.get('variant', 'B5').upper()
    return_mask = request.form.get('return_mask', 'true').lower() == 'true'

    try:
        # Load model (from cache or new)
        try:
            service = get_or_load_model(variant=variant)
        except (ValueError, FileNotFoundError) as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 400

        from config import Config

        # Save uploaded files
        image_path = save_uploaded_file(image_file, Config.UPLOAD_FOLDER)
        mask_path = save_uploaded_file(mask_file, Config.UPLOAD_FOLDER)

        if image_path is None or mask_path is None:
            cleanup_file(image_path)
            cleanup_file(mask_path)
            return jsonify({
                'success': False,
                'error': 'Invalid file type. Allowed types: png, jpg, jpeg'
            }), 400

        # Load ground truth mask
        gt_mask = np.array(Image.open(mask_path).convert('L'))
        # Map value 38 to class 1 (if exists)
        gt_mask[gt_mask == 38] = 1

        # Predict using selected model
        result = service.predict(image_path)
        pred_mask = result['mask']

        # Calculate metrics
        metrics = service.calculate_metrics(pred_mask, gt_mask)

        # Calculate disease statistics
        total_pixels = pred_mask.size
        disease_pixels = np.sum(pred_mask > 0)
        disease_percentage = (disease_pixels / total_pixels) * 100

        # Prepare response
        response_data = {
            'model_variant': variant,
            'metrics': metrics,
            'predictions': {
                'disease_pixels': int(disease_pixels),
                'total_pixels': int(total_pixels),
                'disease_percentage': float(disease_percentage)
            }
        }

        # Add predicted mask if requested
        if return_mask:
            binary_mask = service.create_binary_mask_image(pred_mask)
            response_data['mask_base64'] = encode_image_to_base64(binary_mask)

        # Cleanup uploaded files
        cleanup_file(image_path)
        cleanup_file(mask_path)

        return jsonify({
            'success': True,
            'data': response_data
        })

    except Exception as e:
        # Cleanup on error
        if 'image_path' in locals():
            cleanup_file(image_path)
        if 'mask_path' in locals():
            cleanup_file(mask_path)

        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
