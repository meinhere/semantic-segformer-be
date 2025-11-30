"""
Main Flask Application
"""

from flask import Flask, jsonify
from flask_cors import CORS
import torch
import os

from config import config, Config
from app.routes import segmentation_bp, init_service
from app.services import SegmentationService


def create_app(config_name='default'):
    """
    Application factory

    Args:
        config_name: Configuration name ('development', 'production', 'testing')

    Returns:
        Flask app instance
    """
    app = Flask(__name__)

    # Load configuration
    app.config.from_object(config[config_name])
    config[config_name].init_app(app)

    # Initialize CORS
    CORS(app, resources={
        r"/api/*": {
            "origins": app.config['CORS_ORIGINS']
        }
    })

    # Initialize segmentation service
    try:
        # Determine device
        if app.config['DEVICE'] == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(app.config['DEVICE'])

        print(f"Using device: {device}")

        # Check if model file exists
        if not os.path.exists(app.config['MODEL_PATH']):
            print(f"WARNING: Model file not found at {app.config['MODEL_PATH']}")
            print("Please place your model file in the saved_models folder")
            segmentation_service = None
        else:
            # Initialize service
            segmentation_service = SegmentationService(
                model_path=app.config['MODEL_PATH'],
                variant=app.config['MODEL_VARIANT'],
                num_classes=app.config['NUM_CLASSES'],
                device=device
            )
            print(f"Segmentation service initialized with model variant: {app.config['MODEL_VARIANT']}")

        # Initialize route service
        init_service(segmentation_service)

    except Exception as e:
        print(f"Error initializing segmentation service: {e}")
        init_service(None)

    # Register blueprints
    app.register_blueprint(segmentation_bp)

    # Root endpoint
    @app.route('/')
    def index():
        return jsonify({
            'message': 'Rice Leaf Segmentation API',
            'version': '1.0.0',
            'endpoints': {
                'health': '/api/segmentation/health',
                'model_info': '/api/segmentation/model-info',
                'predict': '/api/segmentation/predict',
                'predict_batch': '/api/segmentation/predict-batch'
            }
        })

    # Error handlers
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            'success': False,
            'error': 'Endpoint not found'
        }), 404

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({
            'success': False,
            'error': 'Internal server error'
        }), 500

    @app.errorhandler(413)
    def request_entity_too_large(error):
        return jsonify({
            'success': False,
            'error': 'File too large. Maximum size is 16MB'
        }), 413

    return app


if __name__ == '__main__':
    # Get configuration from environment
    env = os.environ.get('FLASK_ENV', 'development')

    # Create app
    app = create_app(env)

    # Run app
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
