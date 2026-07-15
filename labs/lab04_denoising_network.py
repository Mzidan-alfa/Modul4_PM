import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons

X, _ = make_moons(
    n_samples=2000,
    noise=0.05
)

X = torch.tensor(
    X,
    dtype=torch.float32
)

noise = torch.randn_like(X)

X_noisy = X + 0.3 * noise

class Denoiser(nn.Module):
    
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)
    
model = Denoiser()

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 500

for epoch in range(epochs):

    prediction = model(X_noisy)

    loss = criterion(
        prediction,
        X
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch % 50 == 0:
        print(
            f"Epoch {epoch}, Loss: {loss.item():.6f}"
        )
        
with torch.no_grad():

    denoised = model(
        X_noisy
    ).numpy()
    
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.scatter(
    X[:,0],
    X[:,1],
    s=3
)
plt.title("Original")

plt.subplot(1,3,2)
plt.scatter(
    X_noisy[:,0],
    X_noisy[:,1],
    s=3
)
plt.title("Noisy")

plt.subplot(1,3,3)
plt.scatter(
    denoised[:,0],
    denoised[:,1],
    s=3
)
plt.title("Denoised")

plt.tight_layout()
plt.show()
plt.savefig(
    "assets/lab04_denoising_result.png"
)