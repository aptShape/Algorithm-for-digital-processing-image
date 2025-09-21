import cv2
import numpy as np


def color_filter(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    bright_mask = cv2.inRange(hsv, np.array([0, 0, 220]), np.array([180, 40, 255]))
    filtered_image = cv2.bitwise_and(image, image, mask=bright_mask)
    return filtered_image


def grayscale(image):
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_img = cv2.dilate(gray_img, kernel=np.ones((3, 3), np.uint8))

    return gray_img


def gaussian_blur(gray_scaled_image):
    blur = cv2.GaussianBlur(gray_scaled_image, (5, 5), 0)
    return blur


def canny_img(blured_image):
    canny = cv2.Canny(blured_image, 130, 220)
    return canny


def roi(image):
    height = image.shape[0]
    width = image.shape[1]
    vertices = np.array([[
        (0, 720),
        (0, 400),
        (width / 2, height / 2),
        ((width / 2) + 165, height / 2),
        (2000, 500),
        (2000, 1000)
    ]], np.int32)

    mask = np.zeros_like(image)
    mask_color = 255
    cv2.fillPoly(mask, vertices, mask_color)
    cropped_img = cv2.bitwise_and(image, mask)
    return cropped_img


def hough_lines(image):
    lines = cv2.HoughLinesP(image, 1, np.pi / 180, threshold=29, minLineLength=28, maxLineGap=5)

    return lines


def draw_lines(image, hough_lines):
    for line in hough_lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(image, (x1, y1), (x2, y2), (30, 255, 0), 2)

    return image


def process_frame(img):
    filtered_img = color_filter(img)

    gray_img = grayscale(filtered_img)

    blur = gaussian_blur(gray_img)

    canny = canny_img(blur)

    roi_img = roi(canny)

    lines = hough_lines(roi_img)

    final_img = draw_lines(img, lines)

    return final_img

    
if __name__ == "__main__":
    cap = cv2.VideoCapture("./example_video.mp4")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter("result_video.avi", fourcc, 30.0, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()

        if ret:
            frame = process_frame(frame)

            out.write(frame)
            cv2.imshow("frame", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break
        else:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
