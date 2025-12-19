# import cv2
# from ultralytics import YOLO

# class VehicleTracker:
#     """A class for tracking and counting vehicles in video streams using YOLOv8 and ByteTrack."""
    
#     def __init__(self, model_path='best.pt', video_path=None):
#         """
#         Initialize the VehicleTracker with model path.
        
#         Args:
#             model_path (str): Path to YOLO model weights
#             video_path (str): Optional path to input video file (not used for GUI)
#         """
#         # Fixed color palette for tracking visualization (BGR format)
#         self.colors = [
#             (0, 0, 255),      # Red
#             (0, 255, 0),      # Green
#             (255, 0, 0),      # Blue
#             (0, 165, 255),    # Orange
#             (128, 0, 128)     # Purple
#         ]
        
#         # Vehicle classes to track and count
#         self.vehicle_classes = ['rickshaw', 'bus', 'truck', 'van', 'car']
        
#         # Initialize counters
#         self.counted_ids = set()
#         self.vehicle_counts = {vehicle: 0 for vehicle in self.vehicle_classes}
        
#         # Load YOLOv8 model
#         try:
#             self.model = YOLO(model_path)
#             print(f"Successfully loaded model: {model_path}")
#         except Exception as e:
#             print(f"Error loading model: {e}")
#             raise
    
#     def process_frame(self, frame):
#         """
#         Process a single frame: detect, track, and annotate vehicles.
        
#         Args:
#             frame: Input video frame
            
#         Returns:
#             numpy.ndarray: Annotated frame with bounding boxes and labels
#         """
#         try:
#             # Perform object tracking with ByteTrack
#             results = self.model.track(frame, tracker='bytetrack.yaml', persist=True)
            
#             # Check if results are available
#             if not results or len(results) == 0:
#                 return frame
                
#             r = results[0]
            
#             # Create annotated frame copy
#             annotated_frame = frame.copy()
            
#             # Check if boxes are available
#             if r.boxes is None or len(r.boxes) == 0:
#                 return annotated_frame
            
#             # Process each detected object
#             for box in r.boxes:
#                 # Filter by confidence threshold
#                 conf = float(box.conf[0])
#                 if conf < 0.75:
#                     continue
                
#                 # Extract bounding box coordinates and metadata
#                 x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
#                 class_id = int(box.cls[0])
#                 track_id = int(box.id[0]) if box.id is not None else -1
#                 class_name = self.model.names[class_id]
                
#                 # Process only vehicle classes of interest
#                 if class_name in self.vehicle_classes:
#                     # Assign color based on track ID for consistent visualization
#                     color = self.colors[track_id % len(self.colors)]
                    
#                     # Draw bounding box
#                     cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
#                     # Create annotation label
#                     label = f"ID:{track_id} {class_name} {conf:.2f}"
                    
#                     # Draw label above bounding box
#                     cv2.putText(
#                         annotated_frame,
#                         label,
#                         (x1, y1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.6,
#                         color,
#                         2
#                     )
                    
#                     # Count vehicle if not already counted
#                     if track_id not in self.counted_ids and track_id != -1:
#                         self.vehicle_counts[class_name] += 1
#                         self.counted_ids.add(track_id)
            
#             return annotated_frame
            
#         except Exception as e:
#             print(f"Error processing frame: {e}")
#             return frame
    
#     def reset_counts(self):
#         """Reset all vehicle counts and tracking IDs."""
#         self.counted_ids = set()
#         self.vehicle_counts = {vehicle: 0 for vehicle in self.vehicle_classes}
#         print("Vehicle counts reset")

import cv2
from ultralytics import YOLO

class PakTrafficVisionTracker:
    """
    PakTrafficVisionTracker
    -----------------------
    A Pakistan-specific vehicle detection, tracking, and counting system
    using a custom-trained YOLOv8 model and ByteTrack.

    Designed to accurately detect local vehicle types such as rickshaws,
    buses, trucks, vans, and cars under real-world Pakistani traffic conditions.
    """
    
    def __init__(self, model_path='best.pt', video_path=None):
        """
        Initialize PakTrafficVision with trained YOLO model.

        Args:
            model_path (str): Path to YOLO model weights trained on Pakistan traffic
            video_path (str): Optional video path (not used in GUI-based processing)
        """
        # Fixed color palette for tracking visualization (BGR)
        self.colors = [
            (0, 0, 255),      # Red
            (0, 255, 0),      # Green
            (255, 0, 0),      # Blue
            (0, 165, 255),    # Orange
            (128, 0, 128)     # Purple
        ]
        
        # Vehicle classes relevant to Pakistan traffic
        self.vehicle_classes = ['rickshaw', 'bus', 'truck', 'van', 'car']
        
        # Tracking & counting state
        self.counted_ids = set()
        self.vehicle_counts = {vehicle: 0 for vehicle in self.vehicle_classes}
        
        # Load YOLOv8 model
        try:
            self.model = YOLO(model_path)
            print(f"[PakTrafficVision] Model loaded successfully: {model_path}")
        except Exception as e:
            print(f"[PakTrafficVision] Model loading failed: {e}")
            raise
    
    def process_frame(self, frame):
        """
        Detect, track, and count vehicles in a single frame.

        Args:
            frame (numpy.ndarray): Input video frame

        Returns:
            numpy.ndarray: Annotated frame with detections and tracking IDs
        """
        try:
            # YOLOv8 + ByteTrack inference
            results = self.model.track(frame, tracker='bytetrack.yaml', persist=True)
            
            if not results or len(results) == 0:
                return frame
                
            r = results[0]
            annotated_frame = frame.copy()
            
            if r.boxes is None or len(r.boxes) == 0:
                return annotated_frame
            
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.75:
                    continue
                
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                class_id = int(box.cls[0])
                track_id = int(box.id[0]) if box.id is not None else -1
                class_name = self.model.names[class_id]
                
                if class_name in self.vehicle_classes:
                    color = self.colors[track_id % len(self.colors)]
                    
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    label = f"ID:{track_id} {class_name} {conf:.2f}"
                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )
                    
                    if track_id not in self.counted_ids and track_id != -1:
                        self.vehicle_counts[class_name] += 1
                        self.counted_ids.add(track_id)
            
            return annotated_frame
            
        except Exception as e:
            print(f"[PakTrafficVision] Frame processing error: {e}")
            return frame
    
    def reset_counts(self):
        """Reset all tracking IDs and vehicle counts."""
        self.counted_ids = set()
        self.vehicle_counts = {vehicle: 0 for vehicle in self.vehicle_classes}
        print("[PakTrafficVision] Vehicle counts reset")
