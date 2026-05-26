import numpy as np
import scipy.signal as signal

def butterworth_bandpass(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, data)

def notch_filter(data, notch_freq, fs, Q=30.0):
    b, a = signal.iirnotch(notch_freq, Q, fs)
    return signal.filtfilt(b, a, data)

def median_filter(data, kernel_size=3):
    return signal.medfilt(data, kernel_size)