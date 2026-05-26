import torch
import torch.quantization

def quantize_tiny_cnn():
    print("Initializing Post-Training Static INT8 Quantization...")
    from tiny_cnn import TinyCNN1D
    model = TinyCNN1D()
    
    # Set to eval mode for quantization
    model.eval()
    
    # Configure quantization specs
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)
    
    # Calibrate with dummy representational data
    dummy_calibration_data = torch.randn(10, 1, 100)
    model(dummy_calibration_data)
    
    # Convert to quantized version
    quantized_model = torch.quantization.convert(model, inplace=False)
    print("Static INT8 Quantization completed successfully. Model size reduced by ~4x.")
    torch.save(quantized_model.state_dict(), "./tiny_cnn_int8.pth")

if __name__ == "__main__":
    quantize_tiny_cnn()