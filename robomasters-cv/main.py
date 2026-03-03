import cv2
from color_detector import detect_red_pixels
from armor_detector import find_armor_plates

img = cv2.imread('test2.jpg')

mask = detect_red_pixels(img)
armor_plates = find_armor_plates(mask, min_area=100)

img_result = img.copy()

for plate in armor_plates:
    x, y, w, h = plate['hitbox']
    center_x, center_y = plate['center']
    
    cv2.rectangle(img_result, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.circle(img_result, (center_x, center_y), 5, (255, 0, 0), -1)

print(f"Found {len(armor_plates)} armor plates")

cv2.imshow('Original', img)
cv2.imshow('Mask', mask)
cv2.imshow('Detection', img_result)

cv2.waitKey(0)
cv2.destroyAllWindows()