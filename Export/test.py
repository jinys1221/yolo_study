from ultralytics import YOLO
import onnxruntime

# model = YOLO("../weights/best.pt")
# model = YOLO("../weights/best.onnx")
# model = YOLO("../weights/best.engine")
# model("D:/study/yolo study/sample_image.jpg")

"""
best.pt 288x512 9 Vehicles, 154.0ms Speed: 27.3ms preprocess, 
154.0ms inference, 95.7ms postprocess per image at shape (1, 3, 288, 512) 

best.onnx 512x512 11 Vehicles, 197.5ms Speed: 7.8ms preprocess, 
.5ms inference, 119.6ms postprocess per image at shape (1, 3, 512, 512) 

best.engine 512x512 11 Vehicles, 6.6ms Speed: 6.2ms preprocess, 
6.6ms inference, 28.0ms postprocess per image at shape (1, 3, 512, 512)

추론 속도
best.pt: inference 154.0ms
best.onnx: inference 197.5ms
best.engine: inference 6.6ms

검출 갯수
best.pt: 9 Vehicles
best.onnx: 11 Vehicles
best.engine: 11 Vehicles

동일 이미지 추론 결과, TensorRT 엔진(best.engine)은 
ONNX 및 PyTorch 모델 대비 가장 빠른 추론 속도를 보였다. 
다만 best.pt는 288x512, best.onnx와 best.engine은 512x512 입력 크기로 
수행되어 검출 개수 차이는 모델 형식 자체보다 입력 해상도 차이의 영향을 받았을 가능성이 있다.
"""
