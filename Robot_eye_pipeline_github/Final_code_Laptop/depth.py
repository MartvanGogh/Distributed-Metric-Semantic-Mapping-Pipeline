import os
import cv2
import torch
import numpy as np
from transformers import pipeline
from PIL import Image

class GPUDepthEstimator:
    """
    A neural depth estimation module that fuses MiDaS relative depth maps 
    with metric ORB-SLAM3 sparse points to generate accurate, real-world 3D depth maps.
    """
    def __init__(self):
        """
        Initializes the Depth Estimation AI.
        Automatically uses your GPU (CUDA) if available, otherwise falls back to CPU.
        """
        self.device = 0 if torch.cuda.is_available() else -1
        if self.device == 0:
            print("[Depth Node] GPU (CUDA) detected! Loading MiDaS onto GPU...")
        else:
            print("[Depth Node] No GPU detected. Loading MiDaS onto CPU...")

        # dpt-hybrid-midas for a balance of speed and accuracy
        self.estimator = pipeline(
            task="depth-estimation", 
            model="Intel/dpt-hybrid-midas", 
            device=self.device
        )

    def estimate_depth(self, rgb_image_np, sparse_points=None, semantic_objects=None):
        """
        Calculates a dense, metric depth map by passing an image through MiDaS and 
        scaling the output using known real-world anchor points from SLAM.

        Arguments:
            rgb_image_np (np.ndarray): The raw BGR image array from the camera.
            sparse_points (List[List[float]], optional): A list of 3D SLAM points [u, v, z_metric] 
                                                         projected into the camera frame.
            semantic_objects (List[Dict], optional): The list of object dictionaries from YOLO, 
                                                     containing binary masks.

        Returns:
            np.ndarray: A 16-bit absolute depth map where each pixel integer represents millimeters.
        """

        # Transformers pipeline expects a PIL Image in RGB format
        rgb_image_pil = Image.fromarray(cv2.cvtColor(rgb_image_np, cv2.COLOR_BGR2RGB))
        
        # Run the Neural Network Forward Pass
        result = self.estimator(rgb_image_pil)
        
        depth_tensor = result["predicted_depth"]
        midas_output = depth_tensor.squeeze().cpu().numpy()
        
        # Convert Disparity to Relative Depth (Add epsilon to avoid division by zero)
        relative_depth = 1.0 / (midas_output + 1e-6)
        
        # Resize the depth map to match exactly the original image size
        original_height, original_width = rgb_image_np.shape[:2]
        relative_depth_resized = cv2.resize(relative_depth, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
        
        # --- SCALE ALIGNMENT USING SLAM POINTS ---
        # Compare the AI's relative depth to the SLAM real-world depth to find the multiplier
        global_scale = 1.0
        if sparse_points is not None and len(sparse_points) > 0:
            scales = []
            for pt in sparse_points:
                u, v, z_slam = int(pt[0]), int(pt[1]), pt[2]
                if 0 <= v < original_height and 0 <= u < original_width:
                    z_ai = relative_depth_resized[v, u]
                    if z_ai > 0:
                        scales.append(z_slam / z_ai)
            if len(scales) > 0:
                global_scale = np.median(scales)

        absolute_depth = relative_depth_resized * global_scale

        # Localized scaling for foreground objects using YOLO masks with robust Least Squares optimization
        if semantic_objects is not None and sparse_points is not None and len(sparse_points) > 0:
            for obj in semantic_objects:
                mask = obj.get('binary_mask')
                if mask is None:
                    continue
                
                z_ai_list = []
                z_slam_list = []

                for pt in sparse_points:
                    u, v, z_slam = int(pt[0]), int(pt[1]), pt[2]
                    if 0 <= v < original_height and 0 <= u < original_width:
                        if mask[v, u] > 0:
                            z_ai = relative_depth_resized[v, u]
                            if z_ai > 0:
                                z_ai_list.append(z_ai)
                                z_slam_list.append(z_slam)

                if len(z_ai_list) > 3:  # Need at least a few points for a valid line fit
                    z_ai_arr = np.array(z_ai_list)
                    z_slam_arr = np.array(z_slam_list)

                    # 1. Filter far outliers using Median Absolute Deviation (MAD)
                    ratios = z_slam_arr / z_ai_arr
                    med_ratio = np.median(ratios)
                    mad = np.median(np.abs(ratios - med_ratio))
                    
                    # Keep points within 2 MAD (effectively ignoring the bad ORB-SLAM points)
                    valid = np.abs(ratios - med_ratio) <= max(2 * mad, 0.1)
                    
                    z_ai_clean = z_ai_arr[valid]
                    z_slam_clean = z_slam_arr[valid]

                    if len(z_ai_clean) >= 2:
                        # 2. Least Squares Optimization: Find the perfect Scale and Shift
                        # We want to solve: z_slam = (scale * z_ai) + shift
                        A = np.vstack([z_ai_clean, np.ones(len(z_ai_clean))]).T
                        scale, shift = np.linalg.lstsq(A, z_slam_clean, rcond=None)[0]
                        
                        # Apply the optimized scale and shift to the whole object!
                        absolute_depth[mask > 0] = (relative_depth_resized[mask > 0] * scale) + shift
                    else:
                        # Fallback if filtering removed too many points
                        absolute_depth[mask > 0] = relative_depth_resized[mask > 0] * med_ratio
                
                elif len(z_ai_list) > 0:
                    # If we only have 1 to 3 points, we can't fit a line, so fall back to simple scale
                    local_scale = np.median(np.array(z_slam_list) / np.array(z_ai_list))
                    absolute_depth[mask > 0] = relative_depth_resized[mask > 0] * local_scale
                
                else:
                    # Zero points on the object: use global scale as fallback
                    absolute_depth[mask > 0] = relative_depth_resized[mask > 0] * global_scale

        # 5. Output Formatting
        if sparse_points is None or len(sparse_points) == 0:
            # TEST MODE: Return raw float32! 
            # This preserves infinite decimal detail and prevents integer overflow.
            return absolute_depth.astype(np.float32)
        else:
            # ROBOT MODE: absolute_depth is in true meters, so * 1000 = millimeters
            # (Real SLAM meters are small enough that they won't overflow uint16)
            return (absolute_depth * 1000.0).astype(np.uint16)

# --- Quick Test Block ---
if __name__ == "__main__":
    depth_node = GPUDepthEstimator()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = r"C:\Users\20233582\OneDrive - TU Eindhoven\year 3\q3\BEP\code\data\test_new_stoelen\test_robotics_auto\mav0\cam0\data\1779191735540168389.png"
    output_path = os.path.join(script_dir, "output_depth.png")
    
    test_image = cv2.imread(image_path)
    
    if test_image is not None:
        print("1. Image loaded. Sending to GPU for depth calculation...")
        # Since we are in test mode, this returns a perfect float32 array
        depth_map_float = depth_node.estimate_depth(test_image)
        
        print("2. GPU Calculation finished! Applying Inverse Depth scaling...")
        
        # Invert the depth (1 / Z) to highlight foreground details and compress the infinite background
        # Added 1e-6 to prevent dividing by zero
        inverse_depth = 1.0 / (depth_map_float + 1e-6)
        
        # Normalize this beautiful float data smoothly into a 0-255 image
        depth_display = cv2.normalize(inverse_depth, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # Apply the color map
        depth_color = cv2.applyColorMap(depth_display, cv2.COLORMAP_INFERNO)
        
        print(f"3. Saving image directly to: {output_path}")
        cv2.imwrite(output_path, depth_color)
        print("4. SUCCESS! Check the folder for the perfectly detailed output_depth.png")
        
    else:
        print(f"Could not find the image at: {image_path}")