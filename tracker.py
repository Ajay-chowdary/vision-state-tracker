import cv2
import numpy as np

def detect_blue_object_state(frame):
    """
    Detect blue object in frame and return its state based on position.
    
    Args:
        frame: BGR image (numpy array)
    
    Returns:
        str: One of "LEFT_ZONE", "CENTER_ZONE", "RIGHT_ZONE", or "IDLE"
    """
    # Convert BGR to HSV (Better for color detection)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define range of Blue color in HSV
    lower_blue = np.array([100, 150, 0])
    upper_blue = np.array([140, 255, 255])
    
    # Threshold the HSV image to get only blue colors
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Find contours (the outline of the blue object)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    state = "IDLE"
    
    if contours:
        # Find the largest contour (the biggest blue object)
        c = max(contours, key=cv2.contourArea)
        
        if cv2.contourArea(c) > 500:  # Filter out small noise
            # Get bounding box coordinates
            x, y, w, h = cv2.boundingRect(c)
            
            # Determine "State" based on position (Logic Layer)
            height, width, _ = frame.shape
            center_x = x + w // 2
            
            if center_x < width // 3:
                state = "LEFT_ZONE"
            elif center_x > 2 * (width // 3):
                state = "RIGHT_ZONE"
            else:
                state = "CENTER_ZONE"
    
    return state

def main():
    # 1. Open the Webcam (0 is usually the default camera)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("System Active. Show a BLUE object to control the state.")

    while True:
        # 2. Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            break

        # 3. Detect blue object and get state
        state = detect_blue_object_state(frame)
        
        # Optional: Draw visualization if blue object detected
        if state != "IDLE":
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_blue = np.array([100, 150, 0])
            upper_blue = np.array([140, 255, 255])
            mask = cv2.inRange(hsv, lower_blue, upper_blue)
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                if cv2.contourArea(c) > 500:
                    x, y, w, h = cv2.boundingRect(c)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Display the State on screen
        cv2.putText(frame, f"State: {state}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show the frame
        cv2.imshow('Environment Tracker', frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()