# Federated Learning Project

## Overview
This project implements federated learning using Flower and PyTorch.

## Features
- 1 Server + 3 Clients
- Multi-class classification (MNIST dataset)
- FedAvg algorithm

## How to Run

### Start Server
python server.py

### Start Clients
python client.py --cid 0 --num_clients 3
python client.py --cid 1 --num_clients 3
python client.py --cid 2 --num_clients 3

## Technologies Used
- Python
- Flower
- PyTorch
