"""Hybrid DFL: 15 shared MSE epochs followed by 50 hybrid SPO+ epochs."""

from nlp_spo_plus.training.cvrp_experiment import run_experiment


if __name__ == "__main__":
    run_experiment("mse_spo_plus")
