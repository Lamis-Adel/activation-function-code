import numpy as np

# Inputs
x1 = 0.05
x2 = 0.10

# Random weights in range [-0.5, 0.5]
weights = np.random.uniform(-0.5, 0.5, 8)

# Bias values
b1 = 0.5
b2 = 0.7

# Hidden layer using tanh activation
h1 = np.tanh(x1*weights[0] + x2*weights[1] + b1)
h2 = np.tanh(x1*weights[2] + x2*weights[3] + b1)

# Output layer using tanh activation
o1 = np.tanh(h1*weights[4] + h2*weights[5] + b2)
o2 = np.tanh(h1*weights[6] + h2*weights[7] + b2)

# Print outputs
print("Output 1:", o1)
print("Output 2:", o2)