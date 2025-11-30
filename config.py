"""
Configuration file untuk Flask application
"""

import os
from pathlib import Path


class Config:
    """Base configuration"""

    # Base directory
    BASE_DIR = Path(__file__).parent.absolute()

    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    DEBUG = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'

    # Upload settings
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

    # Model settings
    MODEL_FOLDER = os.path.join(BASE_DIR, 'saved_models')
    MODEL_PATH = os.environ.get('MODEL_PATH') or os.path.join(MODEL_FOLDER, 'segformer_B5_final.pth')
    MODEL_VARIANT = os.environ.get('MODEL_VARIANT', 'B5')
    NUM_CLASSES = int(os.environ.get('NUM_CLASSES', 2))

    # Device settings
    DEVICE = os.environ.get('DEVICE', 'auto')  # 'auto', 'cuda', 'cpu'

    # CORS settings
    CORS_ORIGINS = os.environ.get('CORS_ORIGINS', '*').split(',')

    # Logging
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')

    @staticmethod
    def init_app(app):
        """Initialize application"""
        # Create necessary directories
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.OUTPUT_FOLDER, exist_ok=True)
        os.makedirs(Config.MODEL_FOLDER, exist_ok=True)


class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False


class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    TESTING = False


class TestingConfig(Config):
    """Testing configuration"""
    DEBUG = True
    TESTING = True


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}
