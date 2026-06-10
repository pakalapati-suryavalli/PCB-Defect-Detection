import cv2
import numpy as np

def load_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (640, 480))
    return img

def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return blur

def detect_defects(reference_path, test_path):
    ref = load_image(reference_path)
    test = load_image(test_path)
    ref_gray = preprocess(ref)
    test_gray = preprocess(test)
    diff = cv2.absdiff(ref_gray, test_gray)
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5,5), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = test.copy()
    defect_count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(result, "DEFECT", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            defect_count += 1
    print(f"Total Defects Found: {defect_count}")
    return result, defect_count

result_img, count = detect_defects("images/good_pcb.jpg", "images/test_pcb.jpg")
cv2.imshow("PCB Defect Detection", result_img)
cv2.waitKey(0)
cv2.destroyAllWindows()