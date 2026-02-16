import numpy as np
from PIL import Image
import io
import time

# Constants for MobileFaceNet
IMAGE_SIZE = 112  # MobileFaceNet expects 112x112
MEAN = 127.5
STD = 128.0
EMBEDDING_DIM = 192  # MobileFaceNet output dimension

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocess image for MobileFaceNet:
    1. Convert to RGB
    2. Resize to 112x112
    3. Normalize: (pixel - 127.5) / 128.0
    4. Add batch dimension
    """
    try:
        # Open image
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Resize
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        
        # Convert to numpy array and normalize
        img_array = np.asarray(image).astype("float32")
        img_array = (img_array - MEAN) / STD
        
        # Add batch dimension (1, 112, 112, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
        
    except Exception as e:
        raise ValueError(f"Error processing image: {e}")

def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2 normalize a vector"""
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm

def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """Convert numpy embedding to bytes for storage"""
    return embedding.astype("float32").tobytes()

def bytes_to_embedding(embedding_bytes: bytes, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Convert bytes back to numpy embedding"""
    return np.frombuffer(embedding_bytes, dtype="float32").reshape(dim)

def get_current_timestamp() -> int:
    """Get current Unix timestamp"""
    return int(time.time())

def validate_image(file) -> bool:
    """Validate that uploaded file is an image"""
    try:
        # Try to open as image
        image = Image.open(io.BytesIO(file))
        image.verify()  # Verify it's an image
        return True
    except Exception:
        return False
    
def validate_person_id_format(person_id: str) -> bool:
    """Validate person ID format (alphanumeric and underscore only)"""
    import re
    return bool(re.match(r'^[a-zA-Z0-9_\-]+$', person_id))