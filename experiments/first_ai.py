import torch
import torch.nn as nn

# 1. Use your RTX 3050 GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", torch.cuda.get_device_name(0))

# 2. Training data (Input X and Answer Y where Y = 2*X + 1)
X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], device=device)
Y = torch.tensor([[3.0], [5.0], [7.0], [9.0], [11.0]], device=device)

# 3. Create a 1-neuron AI model (starts with random guesses)
model = nn.Linear(1, 1).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# 4. Train 500 times so the AI discovers the pattern itself
for step in range(500):
    prediction = model(X)
    loss = loss_fn(prediction, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 5. Test on a brand-new number (X = 10 -> answer should be ~21)
test_input = torch.tensor([[10.0]], device=device)
print("AI prediction for 10:", round(model(test_input).item(), 2))
print("Learned weight (should be ~2.0):", round(model.weight.item(), 4))
print("Learned bias (should be ~1.0):", round(model.bias.item(), 4))
