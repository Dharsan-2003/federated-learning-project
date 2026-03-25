import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import argparse

# -------- Model --------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 13 * 13, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(-1, 16 * 13 * 13)
        x = self.fc1(x)
        return x

# -------- Load Data --------
def load_data(cid, num_clients):
    transform = transforms.ToTensor()
    dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)

    data_size = len(dataset)
    indices = np.arange(data_size)
    split = np.array_split(indices, num_clients)

    client_data = Subset(dataset, split[cid])
    loader = DataLoader(client_data, batch_size=32, shuffle=True)

    return loader

# -------- Train --------
def train(model, loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(1):
        for images, labels in loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

# -------- Flower Client --------
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, num_clients):
        self.model = SimpleCNN()
        self.loader = load_data(cid, num_clients)

    def get_parameters(self, config):
        return [val.detach().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        for param, new_param in zip(self.model.state_dict().values(), parameters):
            param.data = torch.tensor(new_param)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        train(self.model, self.loader)
        return self.get_parameters({}), len(self.loader.dataset), {}

# -------- Main --------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cid", type=int, required=True)
    parser.add_argument("--num_clients", type=int, default=3)
    args = parser.parse_args()

    client = FlowerClient(args.cid, args.num_clients)

    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=client,
    )

if __name__ == "__main__":
    main()