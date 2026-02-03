import unittest
import numpy as np
import cv2
from tracker import detect_blue_object_state


class TestBlueObjectTracker(unittest.TestCase):
    """Unit tests for blue object tracking using synthetic images."""
    
    def setUp(self):
        """Set up test fixtures - create a blank frame."""
        # Create a 600x800 blank (black) BGR image
        self.frame_height = 600
        self.frame_width = 800
        self.blank_frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
    
    def create_blue_rectangle(self, x_start, y_start, width, height):
        """
        Helper method to draw a blue rectangle on a blank frame.
        
        Args:
            x_start: X coordinate of top-left corner
            y_start: Y coordinate of top-left corner
            width: Width of the rectangle
            height: Height of the rectangle
        
        Returns:
            BGR image with blue rectangle
        """
        frame = self.blank_frame.copy()
        # Draw a blue rectangle in BGR format (Blue = [255, 0, 0])
        # Using a bright blue that matches the HSV range in tracker.py
        # HSV range: [100, 150, 0] to [140, 255, 255]
        # We'll use a pure blue in BGR and convert to ensure it's in range
        cv2.rectangle(frame, (x_start, y_start), (x_start + width, y_start + height), 
                     (255, 0, 0), -1)  # -1 fills the rectangle
        return frame
    
    def test_left_zone_detection(self):
        """Test that a blue object on the LEFT side is detected as LEFT_ZONE."""
        # Place blue rectangle in the left third of the frame
        # Left zone is: x < width // 3 (< 266)
        frame = self.create_blue_rectangle(x_start=50, y_start=250, width=100, height=100)
        
        state = detect_blue_object_state(frame)
        
        self.assertEqual(state, "LEFT_ZONE", 
                        "Blue object in left third should be detected as LEFT_ZONE")
    
    def test_center_zone_detection(self):
        """Test that a blue object in the CENTER is detected as CENTER_ZONE."""
        # Place blue rectangle in the center third of the frame
        # Center zone is: width // 3 <= x <= 2 * (width // 3) (266 to 533)
        frame = self.create_blue_rectangle(x_start=350, y_start=250, width=100, height=100)
        
        state = detect_blue_object_state(frame)
        
        self.assertEqual(state, "CENTER_ZONE", 
                        "Blue object in center third should be detected as CENTER_ZONE")
    
    def test_right_zone_detection(self):
        """Test that a blue object on the RIGHT side is detected as RIGHT_ZONE."""
        # Place blue rectangle in the right third of the frame
        # Right zone is: x > 2 * (width // 3) (> 533)
        frame = self.create_blue_rectangle(x_start=650, y_start=250, width=100, height=100)
        
        state = detect_blue_object_state(frame)
        
        self.assertEqual(state, "RIGHT_ZONE", 
                        "Blue object in right third should be detected as RIGHT_ZONE")
    
    def test_no_blue_object_idle(self):
        """Test that a frame with no blue object returns IDLE state."""
        # Use blank frame (all black, no blue)
        state = detect_blue_object_state(self.blank_frame)
        
        self.assertEqual(state, "IDLE", 
                        "Frame with no blue object should return IDLE state")
    
    def test_small_blue_object_ignored(self):
        """Test that very small blue objects (noise) are ignored."""
        # Create a very small blue rectangle (below 500 pixel threshold)
        frame = self.create_blue_rectangle(x_start=100, y_start=250, width=10, height=10)
        
        state = detect_blue_object_state(frame)
        
        self.assertEqual(state, "IDLE", 
                        "Small blue objects (< 500 pixels) should be ignored as noise")
    
    def test_multiple_blue_objects_largest_wins(self):
        """Test that when multiple blue objects exist, the largest one determines state."""
        frame = self.blank_frame.copy()
        
        # Small blue rectangle in left zone
        cv2.rectangle(frame, (50, 250), (100, 300), (255, 0, 0), -1)
        
        # Large blue rectangle in right zone (this should win)
        cv2.rectangle(frame, (650, 200), (750, 400), (255, 0, 0), -1)
        
        state = detect_blue_object_state(frame)
        
        self.assertEqual(state, "RIGHT_ZONE", 
                        "Largest blue object should determine the state")
    
    def test_boundary_left_center(self):
        """Test boundary between LEFT_ZONE and CENTER_ZONE."""
        # Place object right at the boundary (width // 3 = 266)
        # Center of object at x=266 should be CENTER_ZONE
        frame = self.create_blue_rectangle(x_start=216, y_start=250, width=100, height=100)
        # Center will be at 216 + 50 = 266
        
        state = detect_blue_object_state(frame)
        
        self.assertEqual(state, "CENTER_ZONE", 
                        "Object at left/center boundary should be in CENTER_ZONE")
    
    def test_boundary_center_right(self):
        """Test boundary between CENTER_ZONE and RIGHT_ZONE."""
        # Place object right at the boundary (2 * width // 3 = 533)
        # Center of object at x=534 should be RIGHT_ZONE
        frame = self.create_blue_rectangle(x_start=484, y_start=250, width=100, height=100)
        # Center will be at 484 + 50 = 534
        
        state = detect_blue_object_state(frame)
        
        self.assertEqual(state, "RIGHT_ZONE", 
                        "Object at center/right boundary should be in RIGHT_ZONE")


if __name__ == "__main__":
    # Run the tests with verbose output
    unittest.main(verbosity=2)
