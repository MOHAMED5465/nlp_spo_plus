import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyepo.model.opt import optModel
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class cvrpTextDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        opt_model: optModel,
        tokenizer_name: str = "microsoft/deberta-v3-base",
        max_length: int = 128,
        cache_interval: int = 25,
    ):
        self.csv_file = Path(csv_file)
        self.data = pd.read_csv(self.csv_file).reset_index(drop=True)
        required = {"node_texts", "costs", "demands", "capacity"}
        if not required.issubset(self.data.columns):
            raise ValueError(f"Missing dataset columns: {required - set(self.data.columns)}")
        if self.data.empty or self.data[list(required)].isna().any().any():
            raise ValueError("The dataset is empty or contains missing values.")

        self.opt_model = opt_model
        self.max_length = max_length
        self.cache_interval = cache_interval
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.cache_fingerprint = self._cache_fingerprint(self.csv_file)
        self.cache_path = self.csv_file.with_name(
            f"{self.csv_file.stem}_{type(opt_model).__name__}_cache.pt"
        )

        self.w_star = []
        self.z_star = []
        if self.cache_path.exists():
            # only reuse exact solutions for the same data and constraints
            try:
                cache = torch.load(self.cache_path, map_location="cpu", weights_only=True)
                valid = (
                    isinstance(cache, dict)
                    and cache.get("fingerprint") == self.cache_fingerprint
                    and len(cache.get("w_star", [])) == len(cache.get("z_star", []))
                    and len(cache.get("w_star", [])) <= len(self.data)
                )
                if valid:
                    self.w_star = cache["w_star"]
                    self.z_star = cache["z_star"]
                    print(f"Loaded {len(self.w_star)}/{len(self.data)} cached CVRP solutions.")
                else:
                    print("CVRP cache does not match the current dataset; recomputing.")
            except (OSError, ValueError, RuntimeError, TypeError, EOFError) as exc:
                print(f"Invalid CVRP cache ({exc}); recomputing.")

        if len(self.w_star) < len(self.data):
            self._compute_and_save_cache(start_idx=len(self.w_star))

        # tokenize each static description only once
        self.costs = []
        self.input_ids = []
        self.attention_masks = []
        for _, row in self.data.iterrows():
            texts = self._parse_list_string(row["node_texts"])
            costs = np.asarray(self._parse_list_string(row["costs"]), dtype=np.float32)
            if len(texts) != self.opt_model.num_nodes or costs.shape != (self.opt_model.num_cost,):
                raise ValueError("Invalid CVRP instance dimensions.")
            if not np.isfinite(costs).all():
                raise ValueError("Non-finite CVRP costs detected.")
            tokenized = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            self.input_ids.append(tokenized["input_ids"])
            self.attention_masks.append(tokenized["attention_mask"])
            self.costs.append(torch.from_numpy(costs.copy()))

    @staticmethod
    def _parse_list_string(value):
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return ast.literal_eval(value)

    def _cache_fingerprint(self, csv_file):
        # identify the exact csv and optimization parameters
        digest = hashlib.sha256()
        with open(csv_file, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        config = {
            "model_class": type(self.opt_model).__name__,
            "num_nodes": self.opt_model.num_nodes,
            "demands": np.asarray(self.opt_model.demands).tolist(),
            "capacity": float(self.opt_model.capacity),
            "num_vehicles": self.opt_model.num_vehicles,
            "edges": self.opt_model.edges,
            "cache_version": 3,
        }
        digest.update(json.dumps(config, sort_keys=True).encode("utf-8"))
        return digest.hexdigest()

    def _save_cache(self):
        # replace the cache atomically after each completed batch
        payload = {
            "fingerprint": self.cache_fingerprint,
            "w_star": self.w_star,
            "z_star": self.z_star,
        }
        temp = self.cache_path.with_suffix(".pt.tmp")
        torch.save(payload, temp)
        os.replace(temp, self.cache_path)

    def _compute_and_save_cache(self, start_idx=0):
        if hasattr(self.opt_model, "_model"):
            self.opt_model._model.Params.OutputFlag = 0
        print(f"Computing CVRP references: {start_idx}/{len(self.data)} completed.")
        for i in range(start_idx, len(self.data)):
            try:
                costs = np.asarray(self._parse_list_string(self.data.iloc[i]["costs"]), dtype=np.float64)
                if costs.shape != (self.opt_model.num_cost,) or not np.isfinite(costs).all():
                    raise ValueError(f"Invalid cost vector at row {i}.")
                self.opt_model.setObj(costs)
                solution, value = self.opt_model.solve()
                if not np.isfinite(value) or not np.isfinite(solution).all():
                    raise ValueError(f"Non-finite optimization result at row {i}.")
                self.w_star.append(torch.as_tensor(solution, dtype=torch.float32))
                self.z_star.append(torch.tensor(value, dtype=torch.float32))
                if (i + 1) % self.cache_interval == 0:
                    self._save_cache()
                    print(f"CVRP references saved: {i + 1}/{len(self.data)}")
            except Exception:
                self._save_cache()
                raise
        self._save_cache()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_masks[idx],
            "costs": self.costs[idx],
            "w_star": self.w_star[idx],
            "z_star": self.z_star[idx],
        }
