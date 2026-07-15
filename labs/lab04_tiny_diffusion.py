import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

# Generate toy dataset
X, _ = make_moons(
    n_samples=1000,
    noise=0.05
)

plt.figure(figsize=(6,6))
plt.scatter(X[:,0], X[:,1], s=5)
plt.title("Original Data")
plt.savefig("assets/lab04_original.png")
plt.show()

# Forward diffusion
noise = np.random.normal(
    0,
    1,
    X.shape
)

X_noisy = X + 0.5 * noise

plt.figure(figsize=(6,6))
plt.scatter(X_noisy[:,0], X_noisy[:,1], s=5)
plt.title("Noisy Data")
plt.savefig("assets/lab04_noisy.png")
plt.show()

fig, axes = plt.subplots(1,5, figsize=(20,4))

current = X.copy()

for i in range(5):

    current = current + np.random.normal(
        0,
        0.2,
        current.shape
    )

    axes[i].scatter(
        current[:,0],
        current[:,1],
        s=2
    )

    axes[i].set_title(
        f"Step {i+1}"
    )

plt.tight_layout()
plt.show()

