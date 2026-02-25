import jax
import jax.numpy as jnp
from jax import jit

@jit
def detect_density_jax(frame_gray):
    """
    High-performance mathematical kernel to detect 'points of interest'.
    Uses JAX to perform parallelized matrix convolutions.
    """
    # 1. Normalize the frame (0.0 to 1.0)
    img = frame_gray.astype(jnp.float32) / 255.0
    
    # 2. Simple Sobel-like Horizontal Edge Detection Kernel
    kernel = jnp.array([[-1, 0, 1], 
                        [-2, 0, 2], 
                        [-1, 0, 1]])
    
    # Using JAX's lax.conv for raw performance
    # This mimics what happens inside a Convolutional Neural Network
    # but written from scratch.
    img_expanded = img[jnp.newaxis, jnp.newaxis, :, :]
    kernel_expanded = kernel[jnp.newaxis, jnp.newaxis, :, :]
    
    edges = jax.lax.conv(img_expanded, kernel_expanded, (1, 1), 'SAME')
    
    # 3. Thresholding: Find areas with high 'Edge Density'
    # This is a proxy for complex shapes (like a person or a firearm)
    interest_map = jnp.abs(edges) > 0.5
    
    return interest_map[0, 0]

def get_detections(frame):
    """
    Bridge between OpenCV and JAX.
    """
    gray = jax.device_put(frame) # Push data to the optimized device (CPU/GPU)
    gray = jnp.mean(gray, axis=-1) # Grayscale conversion in JAX
    
    density_map = detect_density_jax(gray)
    
    # For the demo, we find the coordinates where density is highest
    # and return them as 'bounding boxes'
    indices = jnp.argwhere(density_map)
    
    if len(indices) > 100: # If we find enough 'interesting' edges
        # Calculate a mock bounding box around the density center
        y_min, x_min = jnp.min(indices, axis=0)
        y_max, x_max = jnp.max(indices, axis=0)
        
        return [{
            "label": "High Density Object", 
            "box": [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)],
            "confidence": 0.89
        }]
    return []