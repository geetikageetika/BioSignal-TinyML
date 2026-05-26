import numpy as np

def extract_statistical_features(x):
    mean = np.mean(x)
    std = np.std(x)
    skew = np.mean((x - mean) ** 3) / (std ** 3 + 1e-6)
    kurt = np.mean((x - mean) ** 4) / (std ** 4 + 1e-6) - 3
    rms = np.sqrt(np.mean(x**2))
    return np.array([mean, std, skew, kurt, rms])