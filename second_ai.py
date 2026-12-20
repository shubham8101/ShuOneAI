import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", torch.cuda.get_device_name(0))

# 1. Data: Curved pattern (Y = X^2)
X = torch.tensor([[-3.0], [-2.0], [-1.0], [0.0], [1.0], [2.0], [3.0]], device=device)
Y = torch.tensor([[9.0], [4.0], [1.0], [0.0], [1.0], [4.0], [9.0]], device=device)

# 2. Multi-layer Neural Network (1 input -> 16 neurons -> 16 neurons -> 1 output)
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# 3. Training Loop (1000 steps)
for step in range(1000):
    prediction = model(X)
    loss = loss_fn(prediction, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

# 4. Test on a new number (2.5^2 = 6.25)
test_input = torch.tensor([[2.5]], device=device)
print("AI prediction for 2.5^2 (should be ~6.25):", round(model(test_input).item(), 2))