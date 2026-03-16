# YOLO 분석 예시
# 주소: https://docs.ultralytics.com/ko/guides/analytics/
# 기능: 탐지 수치 데이터 시각화 (pie / bar / line)

# 방식
"""
마우스 왼쪽 버튼으로 두 개의 경계 상자를 클릭하여 거리를 계산합니다.
마우스 오른쪽 버튼을 사용하여 그려진 모든 점을 삭제합니다.
프레임의 아무 곳이나 마우스 왼쪽 버튼으로 클릭하여 새 포인트를 추가합니다.
"""

import cv2

from ultralytics import solutions

cap = cv2.VideoCapture("D:/study/yolo study/sample video.mp4")
assert cap.isOpened(), "Error reading video file"

# Video writer
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
out = cv2.VideoWriter(
    "analytics_output.avi",
    cv2.VideoWriter_fourcc(*"MJPG"),
    fps,
    (1280, 720),  # this is fixed
)

# Initialize analytics object
analytics = solutions.Analytics(
    show=True,  # display the output
    analytics_type="pie",  # 그래프 유형 line, bar, area, pie
    model="../../weights/yolo26n.pt",  # 모델 파일 경로
    # classes=[0, 2],  # 0 번과 2번 클래스
    classes=list(range(0, 51)) # 0 ~  51 번 클래스
)

# Process video
frame_count = 0
while cap.isOpened():
    success, im0 = cap.read()
    if success:
        frame_count += 1
        results = analytics(im0, frame_count)  # update analytics graph every frame

        # print(results)  # access the output

        out.write(results.plot_im)  # write the video file
        # q 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        break

cap.release()
out.release()
cv2.destroyAllWindows()  # destroy all opened windows