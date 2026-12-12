
import platform
import torch
import cv2
import ultralytics

print("========== SYSTEM INFORMATION ==========")

print("Architecture:", platform.machine())
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("Ultralytics:", ultralytics.__version__)

print("\n========== GPU INFORMATION ==========")

if torch.backends.mps.is_available():
    print("Apple GPU: Available")
    print("Device: MPS")

elif torch.cuda.is_available():
    print("CUDA GPU: Available")

else:
    print("GPU acceleration unavailable.")
    print("Device: CPU")

print("\nEnvironment verification completed!")
