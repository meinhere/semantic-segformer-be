"""
Image Processing Utilities
"""

import os
import uuid
from PIL import Image
import numpy as np
import cv2
from werkzeug.utils import secure_filename


ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(file, upload_folder):
    """
    Save uploaded file dengan nama unik

    Args:
        file: FileStorage object from Flask
        upload_folder: Folder untuk menyimpan file

    Returns:
        str: Path ke file yang disimpan
    """
    if file and allowed_file(file.filename):
        # Generate unique filename
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(upload_folder, filename)

        # Save file
        file.save(filepath)
        return filepath
    return None


def save_image(image_array, output_path):
    """
    Save numpy array sebagai image

    Args:
        image_array: numpy array
        output_path: Path untuk menyimpan image
    """
    if len(image_array.shape) == 2:
        # Grayscale
        cv2.imwrite(output_path, image_array)
    else:
        # RGB
        cv2.imwrite(output_path, cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR))


def encode_image_to_base64(image_array):
    """
    Encode numpy array ke base64 string

    Args:
        image_array: numpy array

    Returns:
        str: base64 encoded string
    """
    import base64
    from io import BytesIO

    if len(image_array.shape) == 2:
        # Grayscale
        pil_img = Image.fromarray(image_array)
    else:
        # RGB
        pil_img = Image.fromarray(image_array.astype(np.uint8))

    buffered = BytesIO()
    pil_img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


def cleanup_file(filepath):
    """Delete file if exists"""
    if filepath and os.path.exists(filepath):
        try:
            os.remove(filepath)
        except Exception as e:
            print(f"Error deleting file {filepath}: {e}")
