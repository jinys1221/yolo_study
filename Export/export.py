"""
best.pt: 학습용, PyTorch에서만 사용
best.onnx: 프레임워크 중립, 다른 환경으로 옮길 때 사용
best.engine: GPU 최적화 모델, 실제 배포용, 속도 최고
"""

from ultralytics import YOLO
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

model = YOLO("../weights/best.pt")

model.export(
    format="engine",
    device=0,
    imgsz=512,
    half=False
)