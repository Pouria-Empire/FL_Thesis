import flwr as fl
from client import FusionClient
from server import get_strategy

def client_fn(cid):
    return FusionClient(cid)

if __name__ == "__main__":
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=3,
        config=fl.server.ServerConfig(num_rounds=2),
        strategy=get_strategy(),
        client_resources={"num_cpus": 4, "num_gpus": 1},
    )