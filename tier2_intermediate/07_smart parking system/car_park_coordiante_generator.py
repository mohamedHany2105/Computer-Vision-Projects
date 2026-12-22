from pathlib import Path

import cv2
from src.utils import Coordinate_denoter

PROJECT_DIR = Path(__file__).resolve().parent


def demostration():
    """It is the demonstration of the car_park_coordinate_generatorçpy .
    """

    
    # creating the Coordinate_generator instance for extracting the car park coordinates
    coordinate_generator=Coordinate_denoter()

    # reading and initialing the coordinates 
    coordinate_generator.read_positions()

    # Use the exact video being processed so the saved coordinates match its frame.
    video_path = PROJECT_DIR / "data" / "source" / "carPark.mp4"
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open parking video: {video_path}")

    ret, image = capture.read()
    capture.release()
    if not ret:
        raise RuntimeError(f"Could not read the first frame from: {video_path}")

    rect_width, rect_height = coordinate_generator.rect_width, coordinate_generator.rect_height

    # serving the GUI window until user terminates it
    while True:

        # Draw the current car park coordinates on the first video frame.
        display_image = image.copy()

        # drawing the current car park coordinates
        for pos in coordinate_generator.car_park_positions: 
            
            # defning the boundaries
            start = tuple(pos)
            end = (pos[0]+rect_width, pos[1]+rect_height)

            # drawing the rectangle into the image
            cv2.rectangle(display_image,start,end,(0,0,255),2)
        
        cv2.imshow("Image",display_image)

        # Left-click adds a bay; middle-click removes the bay under the cursor.
        cv2.setMouseCallback("Image",coordinate_generator.mouseClick)

        # exit condition
        if cv2.waitKey(20) & 0xFF == ord("q"):
            break

    # re-allocating the sources
    cv2.destroyAllWindows()

if __name__ == "__main__":
    demostration()