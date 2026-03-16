# YOLO 블러링 예시
# 주소: https://docs.ultralytics.com/guides/object-blurring/
# 기능: 탐지중인 오브젝트 블러링

"""
Object Blurring 장점
개인 정보 보호: 객체 흐림 효과는 이미지나 비디오에서 민감하거나 개인 식별 정보를 숨겨 개인 정보를 보호하는 효과적인 도구입니다.
선택적 초점: YOLO26은 선택적 블러링을 허용하여 사용자가 특정 객체를 대상으로 할 수 있도록 하며, 개인 정보 보호와 관련 시각 정보 유지 사이의 균형을 보장합니다.
실시간 처리: YOLO26의 효율성은 실시간 객체 블러링을 가능하게 하여 동적 환경에서 즉각적인 개인 정보 보호 강화가 필요한 애플리케이션에 적합합니다.
규정 준수: 시각적 콘텐츠에서 식별 가능한 정보를 익명화하여 조직이 GDPR과 같은 데이터 보호 규정을 준수하도록 지원합니다.
콘텐츠 조정: 미디어 플랫폼에서 부적절하거나 민감한 콘텐츠를 흐리게 처리하면서 전체 컨텍스트를 보존하는 데 유용합니다.
"""

import cv2

from ultralytics import solutions

cap = cv2.VideoCapture("D:/study/yolo study/sample video.mp4")
assert cap.isOpened(), "Error reading video file"

# Video writer
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
video_writer = cv2.VideoWriter("object_blurring_output.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# Initialize object blurrer
blurrer = solutions.ObjectBlurrer(
    show=True,  # display the output
    model="../../weights/yolo26n.pt",  # model for object blurring, e.g., yolo26m.pt
    # line_width=2,  # width of bounding box.
    classes=[0, 2],  # blur specific classes, e.g., person and car with the COCO pretrained model.
    blur_ratio=0.5,  # adjust percentage of blur intensity, value in range 0.1 - 1.0
)

# Process video
while cap.isOpened():
    success, im0 = cap.read()

    if not success:
        print("Video frame is empty or processing is complete.")
        break

    results = blurrer(im0)

    # print(results)  # access the output

    video_writer.write(results.plot_im)  # write the processed frame.

cap.release()
video_writer.release()
cv2.destroyAllWindows()  # destroy all opened windows