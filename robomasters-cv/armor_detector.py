import cv2

def find_armor_plates(mask, min_area=100):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, 
                                     cv2.CHAIN_APPROX_SIMPLE)
    
    armor_plates = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        
        x, y, w, h = cv2.boundingRect(contour)
        center_x = x + w // 2
        center_y = y + h // 2
        
        armor_plates.append({
            'center': (center_x, center_y),
            'hitbox': (x, y, w, h),
            'area': area
        })
    
    return armor_plates