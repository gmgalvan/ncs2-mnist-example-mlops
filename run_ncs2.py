import argparse
import numpy as np
import openvino.runtime as ov
from PIL import Image, ImageOps, ImageFilter

# 1. Argument parsing (same configuration as before)
parser = argparse.ArgumentParser(description="Edge AI: MNIST on Intel NCS2")
parser.add_argument("image", type=str)
parser.add_argument("--threshold", type=int, default=120)
parser.add_argument("--margin", type=float, default=0.25)
parser.add_argument("--crop", type=float, default=0.15)
args = parser.parse_args()

# 2. Image Preprocessing (The exact same battle-tested pipeline)
img = Image.open(args.image).convert('L')
width, height = img.size
cx, cy = width * args.crop, height * args.crop
img_centered = img.crop((cx, cy, width - cx, height - cy))

img_inverted = ImageOps.invert(img_centered)
img_clean = img_inverted.point(lambda p: 255 if p > args.threshold else 0)
img_clean = img_clean.filter(ImageFilter.MedianFilter(size=3))

box = img_clean.getbbox()
if box:
    img_cropped = img_clean.crop(box)
    p = int(max(img_cropped.size) * args.margin)
    img_final = ImageOps.expand(img_cropped, border=p, fill=0).resize((28, 28))
else:
    img_final = img_clean.resize((28, 28))

# Convert to numpy array and normalize exactly like PyTorch (mean 0.1307, std 0.3081)
img_array = np.array(img_final, dtype=np.float32) / 255.0
img_array = (img_array - 0.1307) / 0.3081

# OpenVINO expects shape [Batch, Channels, Height, Width] -> [1, 1, 28, 28]
input_tensor = np.expand_dims(img_array, axis=(0, 1))

# 3. OpenVINO Magic for Intel NCS2
print("Initializing OpenVINO Core...")
core = ov.Core()

print("Loading compiled FP16 model to Intel NCS2...")
# Device "MYRIAD" is the specific internal name for the Intel Neural Compute Stick 2
compiled_model = core.compile_model(model="mnist.xml", device_name="MYRIAD")

# 4. Inference
print("Running inference...")
output_layer = compiled_model.output(0)
result = compiled_model([input_tensor])[output_layer]

# Calculate probabilities (Softmax mathematically applied in Numpy)
exp_scores = np.exp(result[0])
probabilities = exp_scores / np.sum(exp_scores)
prediction = np.argmax(probabilities)
confidence = probabilities[prediction] * 100

print("-" * 30)
print(f"NCS2 PREDICTION: {prediction}")
print(f"Confidence:      {confidence:.2f}%")
print("-" * 30)