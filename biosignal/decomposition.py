import numpy as np
import pywt

def wavelet_decomposition(x, wavelet_name='db4', level=4):
    coeffs = pywt.wavedec(x, wavelet_name, level=level)
    return coeffs