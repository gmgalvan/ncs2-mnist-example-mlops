import torch
from model import TinyCNN

print("Loading model...")
model = TinyCNN()
model.load_state_dict(torch.load('tinycnn_weights.pth', weights_only=True))
model.eval().cpu() # Ensure we are in evaluation mode and on CPU

# Create a dummy tensor with the exact shape expected by the NCS2
dummy_input = torch.randn(1, 1, 28, 28)

print("Exporting to ONNX...")
torch.onnx.export(
    model, 
    dummy_input, 
    "mnist.onnx",
    input_names=["input"], 
    output_names=["logits"],
    opset_version=18, # Export with Opset 18 to match the documented conversion workflow
    dynamic_axes=None
)

print("Success! mnist.onnx file generated and ready for OpenVINO.")
