import tensorflow as tf
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "models/mobilefacenet.tflite")

class FaceEmbeddingModel:
    """Singleton class for face embedding model"""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Load the TFLite model"""
        try:
            self.interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            # Get expected input shape
            self.input_shape = self.input_details[0]['shape']
            print(f"Model loaded successfully. Input shape: {self.input_shape}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def run_inference(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run inference on preprocessed image"""
        self.interpreter.set_tensor(self.input_details[0]["index"], input_tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])
        return output

# Create global model instance
face_model = FaceEmbeddingModel()