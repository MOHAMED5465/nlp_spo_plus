import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from pathlib import Path
import pyepo
import time
import ast
import json
import random
import warnings
# internal imports
from nlp_spo_plus.data.cvrp_text_dataset import cvrpTextDataset
from nlp_spo_plus.models.debertav3_cvrp import DeBERTaCVRP1
from nlp_spo_plus.optimization.cvrp import cvrpMTZModel, cvrpMTZModelRel

# dynamic resolution of project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# is cuda available
print(torch.cuda.is_available())

@dataclass
class TrainConfig:
    # configuration for the two stage dfl training pipeline
    epochs_mse: int = 15
    epochs_spo: int = 50
    batch_size: int = 8 
    lr_encoder: float = 2e-5  
    lr_head: float = 1e-4     
    num_processes: int = 1    
    log_interval: int = 25
    eval_every: int = 5    
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # metadata dynamically tracked for plotting and saving
    nlp_model_name: str = "BaseModel"
    exact_model_name: str = "ExactModel"
    experiment_name: str = "Experiment"
    
    # history for plots
    history_mse_loss: list = field(default_factory=list)
    history_spo_loss: list = field(default_factory=list)
    history_regret: list = field(default_factory=list)


class DeBERTaCVRPTrainer:
    # orchestrates the mse warm up and spo plus fine tuning
    def __init__(
        self, 
        model: nn.Module, 
        opt_model_exact, 
        opt_model_relaxed,
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        config: TrainConfig
    ):
        self.model = model.to(config.device)
        self.opt_model_exact = opt_model_exact      
        self.opt_model_relaxed = opt_model_relaxed  
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config.device

        # absolutely silence gurobi for the evaluation phases to boost speed
        if hasattr(self.opt_model_exact, '_model'):
            self.opt_model_exact._model.Params.OutputFlag = 0
        if self.opt_model_relaxed is not None and hasattr(self.opt_model_relaxed, '_model'):
            self.opt_model_relaxed._model.Params.OutputFlag = 0

        self.save_dir = (PROJECT_ROOT / "models" / "textual_dfl" / config.nlp_model_name / config.experiment_name)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_regret = float("inf")
        self.start_epoch = 1

        self.optimizer = torch.optim.AdamW([
            {'params': self.model.encoder.parameters(), 'lr': self.config.lr_encoder},
            {'params': self.model.edge_head.parameters(), 'lr': self.config.lr_head}
        ])

        self.mse_loss = nn.MSELoss()
        # spo plus uses the relaxed model for fast forward and backward passes
        if self.opt_model_relaxed is not None:
            self.spo_loss = pyepo.func.SPOPlus(self.opt_model_relaxed, processes=self.config.num_processes)

    def _prepare_inputs(self, batch: dict):
        # extracts and formats tensor dimensions from the dataloader
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        if input_ids.dim() == 4: 
            input_ids = input_ids.squeeze(1)
            attention_mask = attention_mask.squeeze(1)
        return input_ids, attention_mask

    def _train_mse_epoch(self, epoch: int) -> float:
        # executes one epoch of mse warm up
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        for batch_idx, batch in enumerate(self.train_loader):
            input_ids, attention_mask = self._prepare_inputs(batch)
            costs = batch["costs"].to(self.device)

            self.optimizer.zero_grad()
            c_pred = self.model(input_ids, attention_mask)
            
            loss = self.mse_loss(c_pred, costs)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            
            if (batch_idx + 1) % self.config.log_interval == 0 or (batch_idx + 1) == num_batches:
                print(f"      [epoch {epoch} | batch {batch_idx + 1}/{num_batches}] mse loss: {loss.item():.4f}")
                
        return total_loss / num_batches

    def _train_spo_epoch(self, epoch: int) -> float:
        # executes one epoch of decision focused learning
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        for batch_idx, batch in enumerate(self.train_loader):
            input_ids, attention_mask = self._prepare_inputs(batch)
            costs = batch["costs"].to(self.device)
            w_star = batch["w_star"].to(self.device)
            z_star = batch["z_star"].to(self.device)

            self.optimizer.zero_grad()
            c_pred = self.model(input_ids, attention_mask)
            
            # gradient calculation via the relaxed model
            loss = self.spo_loss(c_pred, costs, w_star, z_star)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            
            if (batch_idx + 1) % self.config.log_interval == 0 or (batch_idx + 1) == num_batches:
                print(f"      [epoch {epoch} | batch {batch_idx + 1}/{num_batches}] spo+ loss: {loss.item():.4f}")
                
        return total_loss / num_batches

    def _evaluate(self, epoch: int) -> float:
        # evaluates the model by calculating the decision regret
        self.model.eval()
        total_regret = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                input_ids, attention_mask = self._prepare_inputs(batch)
                costs = batch["costs"].cpu().numpy()
                z_star = batch["z_star"].cpu().numpy()

                c_pred = self.model(input_ids, attention_mask).cpu().numpy()

                for i in range(len(c_pred)):
                    # evaluation must be done with the exact solver
                    self.opt_model_exact.setObj(c_pred[i])
                    w_pred, _ = self.opt_model_exact.solve()
                    
                    actual_cost = np.dot(costs[i], w_pred)
                    total_regret += (actual_cost - z_star[i])
                    
                if (batch_idx + 1) % self.config.log_interval == 0 or (batch_idx + 1) == num_batches:
                    print(f"      [epoch {epoch} eval | batch {batch_idx + 1}/{num_batches}] solving exact regret...")

        return total_regret / len(self.val_loader.dataset)


    def _plot_and_save_metrics(self):
        # save metrics for completed epochs
        plot_dir = (
            PROJECT_ROOT / "plots" / "textual_dfl"
            / self.config.nlp_model_name
            / self.config.experiment_name
        )
        plot_dir.mkdir(parents=True, exist_ok=True)

        n_mse = len(self.config.history_mse_loss)
        n_spo = len(self.config.history_spo_loss)
        n_epochs = n_mse + n_spo

        if len(self.config.history_regret) != n_epochs:
            raise ValueError("Inconsistent training history lengths.")

        metrics_df = pd.DataFrame({
            "epoch": np.arange(1, n_epochs + 1),
            "exact_regret": self.config.history_regret,
            "mse_loss": (
                self.config.history_mse_loss
                + [np.nan] * n_spo
            ),
            "spo_loss": (
                [np.nan] * n_mse
                + self.config.history_spo_loss
            )
        })

        metrics_df.to_csv(plot_dir / "metrics.csv", index=False)

        # plot training losses and exact decision regret
        fig, ax1 = plt.subplots(figsize=(10, 6))

        if n_mse:
            ax1.plot(
                range(1, n_mse + 1),
                self.config.history_mse_loss,
                "b--",
                label="MSE Loss"
            )

        if n_spo:
            ax1.plot(
                range(n_mse + 1, n_epochs + 1),
                self.config.history_spo_loss,
                "b-",
                label="Hybrid SPO+ Loss"
            )

        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Training Loss")
        ax1.legend(loc="upper left")

        ax2 = ax1.twinx()
        ax2.plot(
            range(1, n_epochs + 1),
            self.config.history_regret,
            "r-",
            label="Exact Decision Regret"
        )
        ax2.set_ylabel("Decision Regret")
        ax2.legend(loc="upper right")

        plt.title(
            f"{self.config.nlp_model_name} | "
            f"{self.config.experiment_name}"
        )

        fig.tight_layout()
        fig.savefig(plot_dir / "training_metrics.png", dpi=300)
        plt.close(fig)

    def _trainable_weights(self):
        # save only lora and edge-head parameters
        return {
            name: param.detach().cpu().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    def _checkpoint_payload(self, epoch):
        rng = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        return {
            "version": 1,
            "epoch": epoch,
            "epochs_mse": self.config.epochs_mse,
            "epochs_spo": self.config.epochs_spo,
            "num_processes": self.config.num_processes,
            "train_fingerprint": self.train_loader.dataset.cache_fingerprint,
            "val_fingerprint": self.val_loader.dataset.cache_fingerprint,
            "model_name": self.config.nlp_model_name,
            "exact_model": self.config.exact_model_name,
            "experiment": self.config.experiment_name,
            "trainable_weights": self._trainable_weights(),
            "optimizer": self.optimizer.state_dict(),
            "best_val_regret": self.best_val_regret,
            "history_mse_loss": list(self.config.history_mse_loss),
            "history_spo_loss": list(self.config.history_spo_loss),
            "history_regret": list(self.config.history_regret),
            "rng": rng,
        }

    @staticmethod
    def _atomic_torch_save(payload, path):
        # avoid corrupted files when saving is interrupted
        temporary = path.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)

    def _load_resume_checkpoint(self):
        checkpoint_path = self.save_dir / "last.pt"
        if not checkpoint_path.exists():
            return
        # load only checkpoints generated by this project
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checks = {
            "epochs_mse": self.config.epochs_mse,
            "epochs_spo": self.config.epochs_spo,
            "train_fingerprint": self.train_loader.dataset.cache_fingerprint,
            "val_fingerprint": self.val_loader.dataset.cache_fingerprint,
            "model_name": self.config.nlp_model_name,
            "exact_model": self.config.exact_model_name,
            "experiment": self.config.experiment_name,
        }
        for key, expected in checks.items():
            if state.get(key) != expected:
                raise ValueError(f"Resume checkpoint mismatch for {key}.")

        parameters = dict(self.model.named_parameters())
        current_names = {name for name, param in parameters.items() if param.requires_grad}
        saved_names = set(state["trainable_weights"])
        if current_names != saved_names:
            raise ValueError("Trainable model parameters differ from the checkpoint.")
        with torch.no_grad():
            for name, weights in state["trainable_weights"].items():
                parameters[name].copy_(weights.to(parameters[name].device))

        self.optimizer.load_state_dict(state["optimizer"])
        self.best_val_regret = state["best_val_regret"]
        self.config.history_mse_loss = list(state["history_mse_loss"])
        self.config.history_spo_loss = list(state["history_spo_loss"])
        self.config.history_regret = list(state["history_regret"])
        self.start_epoch = int(state["epoch"]) + 1
        if len(self.config.history_regret) != self.start_epoch - 1:
            raise ValueError("Invalid checkpoint history length.")

        rng = state["rng"]
        torch.set_rng_state(rng["torch"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        if torch.cuda.is_available() and "cuda" in rng:
            torch.cuda.set_rng_state_all(rng["cuda"])
        print(f"Resuming after epoch {self.start_epoch - 1}.")

    def fit(self):
        self._load_resume_checkpoint()
        total_epochs = self.config.epochs_mse + self.config.epochs_spo
        for epoch in range(self.start_epoch, total_epochs + 1):
            start_time = time.time()
            if epoch <= self.config.epochs_mse:
                phase = "MSE"
                loss = self._train_mse_epoch(epoch)
                self.config.history_mse_loss.append(loss)
            else:
                phase = "SPO+"
                loss = self._train_spo_epoch(epoch)
                self.config.history_spo_loss.append(loss)

            # evaluate periodically and always at the end of each phase
            do_eval = (
                epoch == 1
                or epoch % self.config.eval_every == 0
                or epoch == self.config.epochs_mse
                or epoch == total_epochs
            )
            regret = self._evaluate(epoch) if do_eval else float("nan")
            self.config.history_regret.append(regret)

            improved = do_eval and np.isfinite(regret) and regret < self.best_val_regret
            if improved:
                self.best_val_regret = regret

            payload = self._checkpoint_payload(epoch)
            self._atomic_torch_save(payload, self.save_dir / "last.pt")
            if improved:
                self._atomic_torch_save(payload, self.save_dir / "best.pt")
                # save inference-ready best weights separately
                self.model.encoder.save_pretrained(self.save_dir / "lora_encoder")
                torch.save(self.model.edge_head.state_dict(), self.save_dir / "edge_head.pth")

            try:
                self._plot_and_save_metrics()
            except Exception as exc:
                warnings.warn(f"Metrics plotting failed after checkpoint save: {exc}")
            print(
                f"Epoch {epoch}/{total_epochs} | {phase}: {loss:.4f} | "
                f"exact regret: {regret:.4f} | {time.time() - start_time:.1f}s"
            )
        print("Training complete. Latest: last.pt | Best: best.pt")

def load_cvrp_parameters(csv_path: Path):
    # load the optimization parameters stored during data generation
    df = pd.read_csv(csv_path, usecols=["demands", "capacity"])

    if df.empty or df.isna().any().any():
        raise ValueError("Missing CVRP parameters in the dataset.")

    demands = np.asarray(
        [int(v) for v in ast.literal_eval(df.iloc[0]["demands"])],
        dtype=int
    )
    capacity = int(df.iloc[0]["capacity"])

    # ensure all instances share the same CVRP constraints
    for raw_demands, raw_capacity in zip(df["demands"], df["capacity"]):
        current_demands = np.asarray(
            [int(v) for v in ast.literal_eval(raw_demands)],
            dtype=int
        )

        if not np.array_equal(current_demands, demands):
            raise ValueError("Inconsistent demands across instances.")

        if int(raw_capacity) != capacity:
            raise ValueError("Inconsistent vehicle capacity across instances.")

    return demands, capacity

if __name__ == "__main__":
    num_clients = 10
    num_vehicles = 3
    num_nodes = num_clients + 1

    # dataset paths
    data_dir = PROJECT_ROOT / "data" / "synthetic" / "textual"
    full_csv_path = data_dir / "dataset_cvrp_nlp.csv"
    train_csv_path = data_dir / "train_temp.csv"
    val_csv_path = data_dir / "val_temp.csv"

    # load the original cvrp parameters
    demands, capacity = load_cvrp_parameters(full_csv_path)

    if len(demands) != num_nodes or demands[0] != 0:
        raise ValueError("Invalid CVRP demand vector.")

    if np.any(demands[1:] < 0) or np.any(demands[1:] > capacity):
        raise ValueError("Invalid customer demands or vehicle capacity.")

    if demands.sum() > num_vehicles * capacity:
        raise ValueError("Insufficient total vehicle capacity.")

    print(f"CVRP demands: {demands.tolist()}")
    print(f"Vehicle capacity: {capacity}")
    print(f"Number of vehicles: {num_vehicles}")

    # initialize optimization models
    opt_model_exact = cvrpMTZModel(
        num_nodes=num_nodes,
        demands=demands,
        capacity=capacity,
        num_vehicles=num_vehicles
    )

    opt_model_relaxed = cvrpMTZModelRel(
        num_nodes=num_nodes,
        demands=demands,
        capacity=capacity,
        num_vehicles=num_vehicles
    )

    # seed model initialization and data shuffling
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # initialize the nlp model and training configuration
    model = DeBERTaCVRP1(num_nodes=num_nodes)

    experiment_name = f"SPO_{opt_model_relaxed.__class__.__name__}"

    config = TrainConfig(
        nlp_model_name=model.__class__.__name__,
        exact_model_name=opt_model_exact.__class__.__name__,
        experiment_name=experiment_name
    )

    # generate reproducible train and validation splits
    df = pd.read_csv(full_csv_path)

    required_columns = ["node_texts", "costs", "demands", "capacity"]

    if not set(required_columns).issubset(df.columns):
        raise ValueError("Missing required dataset columns.")

    if df[required_columns].isna().any().any():
        raise ValueError("Dataset contains missing required values.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)

    train_df.to_csv(train_csv_path, index=False)
    val_df.to_csv(val_csv_path, index=False)

    print(f"Training instances: {len(train_df)}")
    print(f"Validation instances: {len(val_df)}")

    # initialize datasets with exact optimization supervision
    train_dataset = cvrpTextDataset(
        csv_file=str(train_csv_path),
        opt_model=opt_model_exact
    )

    val_dataset = cvrpTextDataset(
        csv_file=str(val_csv_path),
        opt_model=opt_model_exact
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False
    )

    # initialize and run the training pipeline
    trainer = DeBERTaCVRPTrainer(
        model=model,
        opt_model_exact=opt_model_exact,
        opt_model_relaxed=opt_model_relaxed,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )

    trainer.fit()