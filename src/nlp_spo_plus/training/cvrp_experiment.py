"""Shared, reproducible CVRP training for MSE-only and MSE -> hybrid SPO+."""

import ast
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from nlp_spo_plus.data.cvrp_text_dataset import cvrpTextDataset
from nlp_spo_plus.models.debertav3_cvrp import DeBERTaCVRP1
from nlp_spo_plus.optimization.cvrp import cvrpMTZModel, cvrpMTZModelRel


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    num_vehicles: int = 3
    mse_warmup_epochs: int = 15
    branch_epochs: int = 50
    batch_size: int = 8
    lr_encoder: float = 2e-5
    lr_head: float = 1e-4
    spo_processes: int = 1
    # 0: exact evaluation only after the warm-up and at the final epoch
    eval_every: int = 0
    log_interval: int = 25


def project_root():
    return Path(__file__).resolve().parents[3]


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def read_checkpoint(path):
    # only load checkpoints created by this project
    return torch.load(path, map_location="cpu", weights_only=False)


def load_problem(csv_path, num_vehicles):
    frame = pd.read_csv(csv_path)
    if frame.empty or frame[["node_texts", "costs", "demands", "capacity"]].isna().any().any():
        raise ValueError("Empty dataset or missing required values.")
    demands = np.asarray(ast.literal_eval(frame.iloc[0]["demands"]), dtype=int)
    capacity = int(frame.iloc[0]["capacity"])
    for value, cap in zip(frame["demands"], frame["capacity"]):
        if not np.array_equal(np.asarray(ast.literal_eval(value), dtype=int), demands):
            raise ValueError("Inconsistent demands between instances.")
        if int(cap) != capacity:
            raise ValueError("Inconsistent vehicle capacity between instances.")
    if demands[0] != 0 or np.any(demands[1:] < 0) or np.any(demands[1:] > capacity):
        raise ValueError("Invalid customer demands.")
    if demands.sum() > num_vehicles * capacity:
        raise ValueError("Insufficient fleet capacity.")
    return frame, demands, capacity


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng():
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    return rng


def restore_rng(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and "cuda" in rng:
        torch.cuda.set_rng_state_all(rng["cuda"])


class CVRPExperiment:
    def __init__(self, mode, config):
        if mode not in {"mse_only", "mse_spo_plus"}:
            raise ValueError("mode must be mse_only or mse_spo_plus")
        self.mode = mode
        self.cfg = config
        self.root = project_root()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = "DeBERTaCVRP1"
        base_models = self.root / "models/textual_dfl" / self.model_name
        base_plots = self.root / "plots/textual_dfl" / self.model_name
        base_results = self.root / "results/textual_dfl" / self.model_name
        self.warmup_dir = base_models / "shared_mse_warmup"
        self.branch_dir = base_models / mode
        self.plot_dir = base_plots / mode
        self.result_dir = base_results / mode
        for folder in (self.warmup_dir, self.branch_dir, self.plot_dir, self.result_dir):
            folder.mkdir(parents=True, exist_ok=True)

        data_dir = self.root / "data/synthetic/textual"
        full = data_dir / "dataset_cvrp_nlp.csv"
        frame, demands, capacity = load_problem(full, config.num_vehicles)
        n = len(demands)
        self.exact = cvrpMTZModel(n, demands, capacity, config.num_vehicles)
        self.exact._model.Params.OutputFlag = 0
        self.relaxed = None
        if mode == "mse_spo_plus":
            self.relaxed = cvrpMTZModelRel(n, demands, capacity, config.num_vehicles)
            self.relaxed._model.Params.OutputFlag = 0

        # shared split, shared cache files: do not rename the CSVs
        train_csv = data_dir / "train_temp.csv"
        val_csv = data_dir / "val_temp.csv"
        train = frame.sample(frac=0.8, random_state=config.seed)
        val = frame.drop(train.index)
        # preserve the original training-script row ordering
        train.to_csv(train_csv, index=False)
        val.to_csv(val_csv, index=False)
        self.train_dataset = cvrpTextDataset(csv_file=str(train_csv), opt_model=self.exact)
        self.val_dataset = cvrpTextDataset(csv_file=str(val_csv), opt_model=self.exact)
        self.train_loader = DataLoader(self.train_dataset, batch_size=config.batch_size, shuffle=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=config.batch_size, shuffle=False)

        # seed only after dataset construction (tokenization/caching)
        seed_all(config.seed)
        self.model = DeBERTaCVRP1(num_nodes=n).to(self.device)
        self.optimizer = torch.optim.AdamW([
            {"params": self.model.encoder.parameters(), "lr": config.lr_encoder},
            {"params": self.model.edge_head.parameters(), "lr": config.lr_head},
        ])
        self.spo_loss = None
        if self.relaxed is not None:
            import pyepo
            self.spo_loss = pyepo.func.SPOPlus(self.relaxed, processes=config.spo_processes)
        self.train_fingerprint = self.train_dataset.cache_fingerprint
        self.val_fingerprint = self.val_dataset.cache_fingerprint
        self.epoch = 0
        self.history = []
        self.best_regret = float("inf")
        self.pending_eval = False

    def _parameter_state(self):
        return {
            name: value.detach().cpu().clone()
            for name, value in self.model.named_parameters()
            if value.requires_grad
        }

    def _load_parameter_state(self, saved):
        params = dict(self.model.named_parameters())
        active = {name for name, param in params.items() if param.requires_grad}
        if active != set(saved):
            raise ValueError("Trainable parameters differ from checkpoint.")
        with torch.no_grad():
            for name, tensor in saved.items():
                params[name].copy_(tensor.to(params[name].device))

    def _payload(self):
        return {
            "format_version": 1,
            "epoch": self.epoch,
            "config": asdict(self.cfg),
            "train_fingerprint": self.train_fingerprint,
            "val_fingerprint": self.val_fingerprint,
            "model_name": self.model_name,
            "trainable_weights": self._parameter_state(),
            "optimizer": self.optimizer.state_dict(),
            "history": self.history,
            "best_regret": self.best_regret,
            "pending_eval": self.pending_eval,
            "rng": capture_rng(),
        }

    def _load(self, path):
        saved = read_checkpoint(path)
        expected = {
            "format_version": 1,
            "config": asdict(self.cfg),
            "train_fingerprint": self.train_fingerprint,
            "val_fingerprint": self.val_fingerprint,
            "model_name": self.model_name,
        }
        for key, value in expected.items():
            if saved.get(key) != value:
                raise ValueError(f"Checkpoint mismatch: {key}: {path}")
        self._load_parameter_state(saved["trainable_weights"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.epoch = int(saved["epoch"])
        self.history = list(saved["history"])
        self.best_regret = float(saved["best_regret"])
        self.pending_eval = bool(saved["pending_eval"])
        if len(self.history) != self.epoch:
            raise ValueError("Checkpoint history and epoch do not match.")
        restore_rng(saved["rng"])
        print(f"Loaded {path} (epoch {self.epoch})")

    def _batch_inputs(self, batch):
        x = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device)
        if x.ndim == 4:
            x, mask = x.squeeze(1), mask.squeeze(1)
        return x, mask

    def train_epoch(self, epoch, objective):
        self.model.train()
        total = 0.0
        for batch_idx, batch in enumerate(self.train_loader, 1):
            x, mask = self._batch_inputs(batch)
            truth = batch["costs"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            pred = self.model(x, mask)
            if objective == "mse":
                loss = torch.nn.functional.mse_loss(pred, truth)
            else:
                w_star = batch["w_star"].to(self.device)
                z_star = batch["z_star"].to(self.device)
                loss = self.spo_loss(pred, truth, w_star, z_star)
            loss.backward()
            self.optimizer.step()
            total += float(loss.item())
            if batch_idx % self.cfg.log_interval == 0 or batch_idx == len(self.train_loader):
                print(f"epoch {epoch} | {objective} | batch {batch_idx}/{len(self.train_loader)} | loss={loss.item():.4f}")
        return total / len(self.train_loader)

    def exact_regret(self):
        self.model.eval()
        sum_regret = 0.0
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader, 1):
                x, mask = self._batch_inputs(batch)
                preds = self.model(x, mask).detach().cpu().numpy()
                actual = batch["costs"].cpu().numpy()
                z_star = batch["z_star"].cpu().numpy()
                for pred, cost, optimal in zip(preds, actual, z_star):
                    self.exact.setObj(pred)
                    solution, _ = self.exact.solve()
                    sum_regret += float(cost @ solution - optimal)
                if batch_idx % self.cfg.log_interval == 0 or batch_idx == len(self.val_loader):
                    print(f"validation batch {batch_idx}/{len(self.val_loader)}")
        return sum_regret / len(self.val_dataset)

    def save_metrics(self):
        metrics = pd.DataFrame(self.history)
        metrics.to_csv(self.result_dir / "metrics.csv", index=False)
        with open(self.result_dir / "config.json", "w", encoding="utf-8") as handle:
            json.dump({"mode": self.mode, **asdict(self.cfg), "train_fingerprint": self.train_fingerprint,
                       "val_fingerprint": self.val_fingerprint}, handle, indent=2)
        fig, ax = plt.subplots(figsize=(8, 4))
        for obj, subset in metrics.groupby("objective"):
            ax.plot(subset["epoch"], subset["train_loss"], label=f"{obj.upper()} training loss")
        ax.axvline(self.cfg.mse_warmup_epochs, color="gray", ls="--", label="shared MSE warm-up ends")
        ax.set(xlabel="Epoch", ylabel="Training loss", title=f"{self.model_name} | {self.mode} | training loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.plot_dir / "training_loss.png", dpi=300)
        plt.close(fig)

        evaluated = metrics.dropna(subset=["exact_regret"])
        if not evaluated.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(evaluated["epoch"], evaluated["exact_regret"], "o-", label="exact CVRP validation regret")
            ax.axvline(self.cfg.mse_warmup_epochs, color="gray", ls="--", label="shared MSE warm-up ends")
            ax.set(xlabel="Epoch", ylabel="Mean exact regret", title=f"{self.model_name} | {self.mode} | validation")
            ax.legend()
            fig.tight_layout()
            fig.savefig(self.plot_dir / "validation_regret.png", dpi=300)
            plt.close(fig)

    def _evaluate_pending(self, checkpoint_path):
        if not self.pending_eval:
            return
        regret = self.exact_regret()
        self.history[-1]["exact_regret"] = regret
        self.pending_eval = False
        improved = regret < self.best_regret
        if improved:
            self.best_regret = regret
        # commit the finished evaluation so interrupted runs can restart cleanly
        atomic_save(self._payload(), checkpoint_path)
        if improved:
            atomic_save(self._payload(), self.branch_dir / "best.pt")
            self.model.encoder.save_pretrained(self.branch_dir / "lora_encoder")
            torch.save(self.model.edge_head.state_dict(), self.branch_dir / "edge_head.pth")
        self.save_metrics()
        print(f"epoch {self.epoch}: exact validation regret = {regret:.4f}")

    def _needs_eval(self, epoch, total_epochs):
        return (epoch == self.cfg.mse_warmup_epochs
                or epoch == total_epochs
                or (self.cfg.eval_every > 0 and epoch % self.cfg.eval_every == 0))

    def run(self):
        branch_last = self.branch_dir / "last.pt"
        warmup_n = self.cfg.mse_warmup_epochs
        warmup_last = self.warmup_dir / f"epoch_{warmup_n}.pt"
        warmup_progress = self.warmup_dir / "last.pt"
        total = warmup_n + self.cfg.branch_epochs

        if branch_last.exists():
            self._load(branch_last)
            self._evaluate_pending(branch_last)
        elif warmup_last.exists():
            self._load(warmup_last)
            if self.epoch != warmup_n:
                raise ValueError("Shared warm-up checkpoint is not at the branch point.")
            self._evaluate_pending(warmup_last)
            # make the branch independent of the warm-up files
            atomic_save(self._payload(), branch_last)
            atomic_save(self._payload(), self.branch_dir / "best.pt")
            self.save_metrics()
        else:
            if warmup_progress.exists():
                self._load(warmup_progress)
                self._evaluate_pending(warmup_progress)
            else:
                print("Shared MSE warm-up checkpoint not found: training once.")
            for epoch in range(self.epoch + 1, warmup_n + 1):
                start = time.time()
                loss = self.train_epoch(epoch, "mse")
                self.epoch = epoch
                self.history.append({"epoch": epoch, "objective": "mse", "train_loss": loss,
                                     "exact_regret": np.nan})
                self.pending_eval = self._needs_eval(epoch, total)
                atomic_save(self._payload(), warmup_progress)
                if self.pending_eval:
                    self._evaluate_pending(warmup_progress)
                print(f"warm-up {epoch}/{warmup_n} | {time.time() - start:.1f}s")
            if self.epoch != warmup_n:
                raise ValueError("Warm-up did not reach the branching epoch.")
            atomic_save(self._payload(), warmup_last)
            atomic_save(self._payload(), branch_last)
            atomic_save(self._payload(), self.branch_dir / "best.pt")
            self.save_metrics()

        objective = "mse" if self.mode == "mse_only" else "spo_plus"
        for epoch in range(self.epoch + 1, total + 1):
            start = time.time()
            loss = self.train_epoch(epoch, objective)
            self.epoch = epoch
            self.history.append({"epoch": epoch, "objective": objective, "train_loss": loss,
                                 "exact_regret": np.nan})
            self.pending_eval = self._needs_eval(epoch, total)
            # always save before costly evaluation
            atomic_save(self._payload(), branch_last)
            if self.pending_eval:
                self._evaluate_pending(branch_last)
            else:
                self.save_metrics()
            print(f"{self.mode} epoch {epoch}/{total} | {time.time() - start:.1f}s")
        print(f"Completed {self.mode}; outputs: {self.branch_dir}, {self.result_dir}, {self.plot_dir}")


def run_experiment(mode):
    config = ExperimentConfig()
    experiment = CVRPExperiment(mode=mode, config=config)
    experiment.run()
