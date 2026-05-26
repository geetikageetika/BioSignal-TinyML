import numpy as np
import sys
sys.path.append('.')
from biosignal.filters import butterworth_bandpass
from biosignal.features import extract_statistical_features

def run_demo():
    print("BioSignal-TinyML API demo workflow:")
    # Create fake ECG signal
    t = np.linspace(0, 10, 1000)
    ecg = np.sin(2 * np.pi * 1.5 * t) + np.random.normal(0, 0.2, 1000)
    
    # Preprocess
    filtered = butterworth_bandpass(ecg, 0.5, 30.0, 100)
    features = extract_statistical_features(filtered)
    print(f"Filtered signal successfully. Extracted statistical feature vector: {features}")

if __name__ == "__main__":
    run_demo()