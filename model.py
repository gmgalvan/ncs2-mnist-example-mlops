import torch.nn as nn
import torch.nn.functional as F

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 1 canal de entrada (blanco y negro), 16 filtros de salida, kernel 3x3
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        # Capas densas (fully connected) para la clasificación final
        self.fc1   = nn.Linear(32 * 7 * 7, 64)
        self.fc2   = nn.Linear(64, 10) # 10 salidas (dígitos del 0 al 9)

    def forward(self, x):
        # Pasa por convolución -> función de activación ReLU -> reducción de tamaño (MaxPool)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        # Aplana la matriz a un vector 1D para las capas densas
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))