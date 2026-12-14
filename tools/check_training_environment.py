
import sys
import cv2

print("\n===== FLOODNET TRAINING ENVIRONMENT =====")

print("Python:", sys.version)
print("OpenCV:", cv2.__version__)

try:
    import torch

    print("\nPyTorch:", torch.__version__)
    print("CUDA compiled version:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():

        torch.cuda.init()

        device = torch.cuda.get_device_properties(0)

        print("\n===== GPU INFORMATION =====")
        print("GPU:", device.name)
        print("VRAM:", round(device.total_memory / 1024**3, 2), "GB")
        print("Compute capability:", device.major, device.minor)

        free, total = torch.cuda.mem_get_info()

        print("Free GPU memory:", round(free / 1024**3, 2), "GB")
        print("Total GPU memory:", round(total / 1024**3, 2), "GB")

        x = torch.randn(
            1024, 1024,
            device="cuda"
        )

        y = x @ x

        torch.cuda.synchronize()

        print("GPU computation test: PASSED")

    else:
        print("WARNING: CUDA GPU is not available.")

except ImportError:
    print("\nPyTorch is NOT installed in this environment.")

except Exception as e:
    print("\nGPU CHECK ERROR:", str(e))

print("\n===== ENVIRONMENT CHECK FINISHED =====")
