import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Parameters
# -------------------------
N = 256
dx = 1e-6

x = (np.arange(N) - N//2) * dx
y = (np.arange(N) - N//2) * dx
X, Y = np.meshgrid(x, y)

# -------------------------
# Helper: soft circular disk
# -------------------------
def soft_disk(X, Y, x0, y0, radius, edge_width, value):
    R = np.sqrt((X - x0)**2 + (Y - y0)**2)
    return value * 0.5 * (1 - np.tanh((R - radius) / edge_width))

# -------------------------
# Build sample
# -------------------------

# background
phi = np.zeros_like(X)

# large gray disk in the center
phi += soft_disk(
    X, Y,
    x0=0e-6,
    y0=0e-6,
    radius=18e-6,
    edge_width=2.5e-6,
    value=0.45
)

# upper-left bright spot
phi += soft_disk(
    X, Y,
    x0=-5e-6,
    y0=-4e-6,
    radius=6e-6,
    edge_width=1.2e-6,
    value=0.55
)

# lower-right bright spot
phi += soft_disk(
    X, Y,
    x0=4e-6,
    y0=5e-6,
    radius=4.2e-6,
    edge_width=1.0e-6,
    value=0.50
)

# clip so display stays in [0,1]
phi = np.clip(phi, 0, 1.0)

# -------------------------
# Display
# -------------------------
plt.figure(figsize=(6,6))
plt.imshow(phi, cmap="gray", vmin=0, vmax=1)
plt.title("Custom Simulated Phase Sample")
plt.axis("off")
plt.show()