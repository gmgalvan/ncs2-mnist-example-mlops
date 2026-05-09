import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from model import TinyCNN

# 1. Load the test dataset (just to get example images)
tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
test_data = datasets.MNIST('./data', train=False, download=True, transform=tfm)

# 2. Instantiate the model and load the trained weights
model = TinyCNN()
model.load_state_dict(torch.load('tinycnn_weights.pth', weights_only=True))
model.eval() # Inference mode (turns off training features like Dropout/BatchNorm)

# 3. Take a test image (example: the first image)
index = 0
image_tensor, real_label = test_data[index]

# PyTorch expects batches, so we add an extra dimension: [1, 1, 28, 28]
input_batch = image_tensor.unsqueeze(0) 

# 4. Make the prediction
with torch.no_grad():
    logits = model(input_batch)
    prediction = logits.argmax(dim=1).item()

print(f"Real Label: {real_label}")
print(f"Model Prediction: {prediction}")
if prediction == real_label:
    print("The model guessed correctly!")

# Optional: Show the image if you are in an environment with a display
# image_display = image_tensor.squeeze().numpy()
# plt.imshow(image_display, cmap='gray')
# plt.title(f"Real: {real_label} | Prediction: {prediction}")
# plt.show()