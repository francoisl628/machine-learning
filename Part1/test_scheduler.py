
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.1, total_steps=5)

for i in range(10):
    optimizer.step()
    try:
        scheduler.step()
        print(f"Step {i+1}: LR {scheduler.get_last_lr()}")
    except Exception as e:
        print(f"Step {i+1}: Error {e}")
