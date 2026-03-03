import cv2
import numpy as np

# Read an image (download any image and put it in same folder)
img = cv2.imread('test.jpg')

if img is None:
    print("Error: Could not read image")
else:
    # Display original
    cv2.imshow('Original', img)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imshow('Grayscale', gray)
    
    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cv2.imshow('HSV', hsv)
    
    # Wait for key press
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("OpenCV is working!")