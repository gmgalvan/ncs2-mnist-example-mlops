# test_real_image.py
import argparse
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps, ImageFilter
from model import TinyCNN

# 1. Argument definition
parser = argparse.ArgumentParser(description="MLOps Inference: MNIST with real photos")
parser.add_argument("image", type=str, help="Path to the image (e.g., 6.jpeg)")
parser.add_argument("--threshold", type=int, default=120, help="Binarization threshold (0-255)")
parser.add_argument("--margin", type=float, default=0.25, help="Padding around the number")
parser.add_argument("--crop", type=float, default=0.30, help="Percentage of borders to ignore (0.0 to 0.5)")
args = parser.parse_args()

print(f"--- Configuration: Crop {args.crop} | Threshold {args.threshold} | Margin {args.margin} ---")

try:
    img = Image.open(args.image).convert('L')
except FileNotFoundError:
    print(f"Error: Could not find {args.image}")
    exit()

# 2. Auto-Focus (Using the --crop parameter to remove edges)
width, height = img.size
cx = width * args.crop
cy = height * args.crop
img_centered = img.crop((cx, cy, width - cx, height - cy))

# 3. Preprocessing
img_inverted = ImageOps.invert(img_centered)
img_clean = img_inverted.point(lambda p: 255 if p > args.threshold else 0)
# --- THE SCALPEL: Erase the fine lines of the paper grid ---
img_clean = img_clean.filter(ImageFilter.MedianFilter(size=3))

# 4. Auto-Crop and resizing
box = img_clean.getbbox()
if box:
    img_cropped = img_clean.crop(box)
    p = int(max(img_cropped.size) * args.margin)
    img_final = ImageOps.expand(img_cropped, border=p, fill=0).resize((28, 28))
else:
    img_final = img_clean.resize((28, 28))

img_final.save("debug_img.png")

# 5. Inference
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
img_tensor = transform(img_final).unsqueeze(0)

model = TinyCNN()
model.load_state_dict(torch.load('tinycnn_weights.pth', weights_only=True))
model.eval()

with torch.no_grad():
    logits = model(img_tensor)
    pred = logits.argmax(dim=1).item()
    conf = F.softmax(logits, dim=1)[0][pred].item() * 100

print(f"RESULT: {pred} ({conf:.2f}% confidence)")