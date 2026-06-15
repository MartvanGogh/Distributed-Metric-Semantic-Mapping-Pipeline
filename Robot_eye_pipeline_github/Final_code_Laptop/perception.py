import os 
import cv2
import numpy as np
from ultralytics import YOLO

class SemanticPerception:
    """
    A wrapper class for the YOLOv8 instance segmentation neural network.
    It processes raw RGB images and extracts isolated binary masks and class labels
    for specific objects of interest (e.g., furniture, people).
    """

    def __init__(self, model_path='yolov8n-seg.pt', target_classes=None):

        """
        Initializes the YOLOv8 segmentation model.

        Arguments:
            model_path (str): Path to the YOLO weights file. Defaults to 'yolov8n-seg.pt' (nano model).
            target_classes (List[int], optional): A list of COCO dataset class IDs to track. 
                                                  If None, defaults to common room objects.
        """

        print("[Perception] Loading YOLOv8 Segmentation model...")
        self.model = YOLO(model_path)

        # If there are no target classes specified, use the default indoor robotics list
        # COCO IDs: 0: person, 2: car, 56: chair, 57: couch, 60: dining table
        # 62: tv/monitor, 63: laptop, 73: bookcase
        if target_classes is None:
           self.target_classes = [0, 2, 56, 57, 60, 62, 63, 73] 
        else:
            self.target_classes = target_classes

    def segment_objects(self, rgb_image):

        """
        Processes an RGB image to find objects and generate pixel-perfect binary masks for each.

        Arguments:
            rgb_image (np.ndarray): The raw BGR/RGB image array from the camera.

        Returns:
            Dict: A structured dictionary containing:
                - 'masked_image': The original image with the background blacked out.
                - 'objects_found': A list of dictionaries, where each dict contains the 
                                   class_id, class_name, confidence, and binary_mask of one object.
        """        

        #Run the AI forward pass to get the raw predictions (bounding boxes, class IDs, confidence scores, and segmentation masks)
        results = self.model.predict(
            source=rgb_image, 
            classes=self.target_classes, 
            retina_masks=True,
            verbose=False 
        )
        
        result = results[0]
        
        # Create an empty dictionary to hold the rich semantic data
        semantic_data = {
            "masked_image": np.zeros_like(rgb_image),
            "objects_found": []
        }

        # If YOLO found absolutely nothing, return the empty dictionary immediately 
        if result.masks is None:
            return semantic_data

        # Pull the AI data off the GPU and into standard Python memory (CPU)
        masks = result.masks.data.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy() # This holds the ID (e.g., 56)
        confidences = result.boxes.conf.cpu().numpy() # How confident YOLO is
        
        # Rebuild the master mask for the image cutout (All objects combined)
        master_mask = np.any(masks, axis=0).astype(np.uint8) # Combine all object masks into one master mask
        master_mask = cv2.resize(master_mask, (rgb_image.shape[1], rgb_image.shape[0]), interpolation=cv2.INTER_NEAREST) # Resize the master mask to match the original image size
        semantic_data["masked_image"] = cv2.bitwise_and(rgb_image, rgb_image, mask=master_mask) 

        # Loop through every single object YOLO found and save its specific data
        for i in range(len(class_ids)):
            class_id = int(class_ids[i])
            class_name = self.model.names[class_id] # Translates 56 to "chair"
            
            # Resize this specific object's mask
            single_mask = cv2.resize(masks[i], (rgb_image.shape[1], rgb_image.shape[0]), interpolation=cv2.INTER_NEAREST)
            
            # Save it to our list
            semantic_data["objects_found"].append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidences[i],
                "binary_mask": single_mask # We will need this for Open3D later!
            })
            
        return semantic_data




# ==========================================
# --- LOCAL TEST BLOCK ---
# ==========================================
if __name__ == "__main__":
    perceptor = SemanticPerception()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, "data", "test_frame.png")
    
    test_image = cv2.imread(image_path)
    
    if test_image is not None:
        # Now it returns our rich data dictionary
        output_data = perceptor.segment_objects(test_image)
        
        # Let's print exactly what YOLO remembered!
        print("\n--- YOLO FOUND THE FOLLOWING OBJECTS ---")
        for obj in output_data["objects_found"]:
            print(f"Found a '{obj['class_name']}' with {obj['confidence']*100:.1f}% confidence!")
            
        cv2.imshow("Original", test_image)
        cv2.imshow("Semantic Cutout", output_data["masked_image"])
        cv2.waitKey(0)
    else:
        print(f"Could not find the image at: {image_path}")