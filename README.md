# BioSignal-TinyML ⚡
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![TinyML](https://img.shields.io/badge/TinyML-Framework-purple.svg)](https://tinyml.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

BioSignal-TinyML is a lightweight, high-performance library for biomedical signal preprocessing, feature extraction, and deep learning model quantization (INT8) targeted at resource-constrained microcontrollers and edge systems.

## Key Features
- **Filtering Modules**: Butterworth bandpass, Notch filter, Median filter
- **Decomposition**: Discrete Wavelet Transform (DWT), Empirical Mode Decomposition (EMD)
- **Quantization Support**: Native PyTorch Static INT8 post-training quantization to reduce memory footprint by 4x.

## Performance
- **Model Footprint**: <100 KB
- **FP32 size**: 120 KB ──► **INT8 Quantized size**: 32 KB
- **Edge Inference Power draw**: ~2.3 Watts (NVIDIA Jetson Nano)

## Usage
Run calibration and quantization:
```bash
python models/quantized_model.py
```
Run end-to-end demo:
```bash
python examples/ecg_example.py
```

## License
MIT License
Copyright (c) 2026 Dr. Geetika Srivastava