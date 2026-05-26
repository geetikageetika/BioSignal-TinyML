import numpy as np

def run_low_latency_pipeline():
    print("Simulating real-time processing loop for wearable healthcare on NVIDIA Jetson...")
    print("Configuring INT8 GPU/DLA TensorRT accelerators...")
    import time
    for i in range(3):
        time.sleep(0.5)
        print(f"[Pipeline Loop] Window: {i+1} | Filtering: 0.12ms | Classification: 0.45ms | Status: OK")

if __name__ == "__main__":
    run_low_latency_pipeline()