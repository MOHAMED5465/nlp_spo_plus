
import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nlp_spo_plus.optimization.cvrp import cvrpMTZModel


# experiment configuration
N_VALIDATION = 20
SEED = 42

# original dataset generation parameters
POLY_DEGREE = 4
NOISE_WIDTH = 0.1
DATA_SEED = 135
NUM_VEHICLES = 3

# resolve project root from scripts/ or scripts/diagnostics/
SCRIPT_PATH = Path(__file__).resolve()
ROOT = next(
    parent
    for parent in SCRIPT_PATH.parents
    if (parent / "src/nlp_spo_plus").is_dir()
)

DATA_PATH = ROOT / "data/synthetic/textual/dataset_cvrp_nlp.csv"
PLOT_DIR = ROOT / "plots/diagnostics/text_signal"
RESULT_DIR = ROOT / "results/diagnostics/text_signal"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def parse_costs(frame):
    # parse the stored cost vectors
    return np.stack([
        np.asarray(ast.literal_eval(value), dtype=np.float64)
        for value in frame["costs"]
    ])


def save_plot(filename, fig, num_nodes, num_instances):
    # include experimental parameters in each figure
    metadata = (
        f"deg={POLY_DEGREE}  |  noise_width={NOISE_WIDTH}  |  "
        f"N={num_nodes}  |  K={NUM_VEHICLES}  |  "
        f"n_val={num_instances}  |  seed={SEED}"
    )

    fig.text(
        0.5,
        0.015,
        metadata,
        ha="center",
        va="bottom",
        fontsize=9,
        color="dimgray",
    )

    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# load the original dataset
df = pd.read_csv(DATA_PATH)

required = {"costs", "demands", "capacity"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

# reproduce the original 80/20 split
train_df = df.sample(frac=0.8, random_state=SEED)
val_df = df.drop(train_df.index)

# use a fixed subset for the diagnostic
val_df = val_df.sample(
    n=min(N_VALIDATION, len(val_df)),
    random_state=SEED,
)

c_train = parse_costs(train_df)
c_val = parse_costs(val_df)

demands = np.asarray(
    ast.literal_eval(df.iloc[0]["demands"]),
    dtype=int,
)

capacity = int(df.iloc[0]["capacity"])
num_nodes = len(demands)

edges = [
    (i, j)
    for i in range(num_nodes)
    for j in range(num_nodes)
    if i != j
]

if c_train.shape[1] != len(edges):
    raise ValueError("Cost vector dimensions do not match the CVRP graph.")

print("=== experiment configuration ===")
print(f"Dataset instances: {len(df)}")
print(f"Training instances: {len(train_df)}")
print(f"Validation instances tested: {len(val_df)}")
print(f"Nodes: {num_nodes}")
print(f"Vehicles: {NUM_VEHICLES}")
print(f"Capacity: {capacity}")
print(f"Degree: {POLY_DEGREE}")
print(f"Noise width: {NOISE_WIDTH}")
print(f"Data seed: {DATA_SEED}")


# construct the additive node-cost design matrix
A = np.zeros((len(edges), num_nodes))

for e, (i, j) in enumerate(edges):
    A[e, i] = 1.0
    A[e, j] = 1.0

# calculate mean costs using training data only
c_mean = c_train.mean(axis=0)


# diagnostic 1: non-additive cost variations
additive_ratios = []

for c in c_val:
    delta = c - c_mean

    coefficients, *_ = np.linalg.lstsq(
        A,
        delta,
        rcond=None,
    )

    residual = delta - A @ coefficients

    ratio = np.linalg.norm(residual) / max(
        np.linalg.norm(delta),
        1e-12,
    )

    additive_ratios.append(float(ratio))


# construct the exact cvrp model
model = cvrpMTZModel(
    num_nodes=num_nodes,
    demands=demands,
    capacity=capacity,
    num_vehicles=NUM_VEHICLES,
)

model._model.Params.OutputFlag = 0


# solve the mean-cost baseline
model.setObj(c_mean)
w_mean, _ = model.solve()

results = []

# diagnostic 2: evaluate decision regret
for idx, c in enumerate(c_val, start=1):
    model.setObj(c)
    w_star, z_star = model.solve()

    optimal_cost = float(z_star)
    baseline_cost = float(c @ w_mean)

    regret = baseline_cost - optimal_cost
    relative_regret = regret / max(abs(optimal_cost), 1e-12)

    vehicles_used = int(round(sum(
        w_star[e]
        for e, (i, j) in enumerate(edges)
        if i == 0
    )))

    results.append({
        "instance": idx,
        "original_dataset_index": int(val_df.index[idx - 1]),
        "optimal_cost": optimal_cost,
        "baseline_cost": baseline_cost,
        "regret": regret,
        "relative_regret": relative_regret,
        "relative_regret_percent": 100 * relative_regret,
        "additive_residual_ratio": additive_ratios[idx - 1],
        "different_solution": int(
            not np.array_equal(w_mean, w_star)
        ),
        "vehicles_used": vehicles_used,
    })

    print(
        f"Instance {idx}/{len(c_val)} | "
        f"regret={regret:.4f} | "
        f"relative={100 * relative_regret:.2f}%"
    )


# save instance-level results
metrics = pd.DataFrame(results)

metrics.to_csv(
    RESULT_DIR / "instance_metrics.csv",
    index=False,
)


# plot 1: non-additive variation
fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    metrics["additive_residual_ratio"],
    bins=10,
    edgecolor="black",
    alpha=0.85,
)

mean_ratio = metrics["additive_residual_ratio"].mean()

ax.axvline(
    mean_ratio,
    linestyle="--",
    linewidth=1.5,
    label=f"Mean = {mean_ratio:.3f}",
)

ax.set_xlabel("Relative non-additive residual (L2 norm)")
ax.set_ylabel("Number of instances")
ax.set_title("Non-additive variation in CVRP costs")
ax.legend()

save_plot(
    "additive_residuals.png",
    fig,
    num_nodes,
    len(metrics),
)


# plot 2: absolute regret
fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    metrics["instance"],
    metrics["regret"],
    alpha=0.85,
)

mean_regret = metrics["regret"].mean()

ax.axhline(
    mean_regret,
    linestyle="--",
    linewidth=1.5,
    label=f"Mean regret = {mean_regret:.2f}",
)

ax.set_xlabel("Validation instance")
ax.set_ylabel("Absolute decision regret")
ax.set_title("Mean-cost baseline: decision regret")
ax.set_xticks(metrics["instance"])
ax.legend()

save_plot(
    "baseline_regrets.png",
    fig,
    num_nodes,
    len(metrics),
)


# plot 3: relative regret
fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    metrics["instance"],
    metrics["relative_regret_percent"],
    alpha=0.85,
)

mean_relative = metrics["relative_regret_percent"].mean()

ax.axhline(
    mean_relative,
    linestyle="--",
    linewidth=1.5,
    label=f"Mean = {mean_relative:.2f}%",
)

ax.set_xlabel("Validation instance")
ax.set_ylabel("Relative decision regret (%)")
ax.set_title("Mean-cost baseline: relative decision regret")
ax.set_xticks(metrics["instance"])
ax.legend()

save_plot(
    "relative_regrets.png",
    fig,
    num_nodes,
    len(metrics),
)


# plot 4: optimal vs baseline decision costs
fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(
    metrics["optimal_cost"],
    metrics["baseline_cost"],
    alpha=0.85,
)

lower = min(
    metrics["optimal_cost"].min(),
    metrics["baseline_cost"].min(),
)

upper = max(
    metrics["optimal_cost"].max(),
    metrics["baseline_cost"].max(),
)

ax.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    label="Optimal = baseline",
)

ax.set_xlabel("Optimal cost")
ax.set_ylabel("Mean-cost baseline decision cost")
ax.set_title("Optimal vs baseline decision costs")
ax.set_aspect("equal", adjustable="box")
ax.legend()

save_plot(
    "optimal_vs_baseline.png",
    fig,
    num_nodes,
    len(metrics),
)


# save generation and evaluation metadata
metadata = {
    "poly_degree": POLY_DEGREE,
    "noise_width": NOISE_WIDTH,
    "data_seed": DATA_SEED,
    "evaluation_seed": SEED,
    "total_instances": len(df),
    "training_instances": len(train_df),
    "validation_instances_tested": len(metrics),
    "num_nodes": num_nodes,
    "num_clients": num_nodes - 1,
    "num_vehicles": NUM_VEHICLES,
    "capacity": capacity,
    "baseline": "optimal route under mean training costs",
    "optimization_model": "cvrpMTZModel",
}

pd.Series(metadata).to_csv(
    RESULT_DIR / "metadata.csv",
    header=["value"],
)


# save numerical summary
summary = {
    "n_validation": len(metrics),
    "mean_additive_residual_ratio": (
        metrics["additive_residual_ratio"].mean()
    ),
    "std_additive_residual_ratio": (
        metrics["additive_residual_ratio"].std(ddof=1)
    ),
    "mean_regret": metrics["regret"].mean(),
    "std_regret": metrics["regret"].std(ddof=1),
    "median_regret": metrics["regret"].median(),
    "mean_relative_regret_percent": (
        metrics["relative_regret_percent"].mean()
    ),
    "fraction_different_solutions": (
        metrics["different_solution"].mean()
    ),
    "min_vehicles_used": metrics["vehicles_used"].min(),
    "max_vehicles_used": metrics["vehicles_used"].max(),
}

pd.Series(summary).to_csv(
    RESULT_DIR / "summary.csv",
    header=["value"],
)

print("\n=== diagnostic summary ===")

for key, value in summary.items():
    print(f"{key}: {value:.6f}")

print(f"\nFigures saved to: {PLOT_DIR}")
print(f"Results saved to: {RESULT_DIR}")