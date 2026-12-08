
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# =========================
# Configuration
# =========================
N_RUNS = 5
N_BOOTSTRAP = 10000

METHOD_A_DIR = Path("/home/cai/project/bm25_embedding/tools/res2")
METHOD_B_DIR = Path("/home/cai/project/bm25_embedding/tools/res1")


# =========================
# Load results
# =========================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================
# Calculate Accuracy
# =========================
def calculate_accuracy(data, indices=None):
    if indices is None:
        indices = np.arange(len(data))

    y_true = [data[i]["ground_truth"] for i in indices]
    y_pred = [data[i]["answer"] for i in indices]

    return accuracy_score(y_true, y_pred)


# =========================
# Paired Bootstrap
# =========================
def paired_bootstrap(data_a, data_b, n_bootstrap=10000, seed=None):

    assert len(data_a) == len(data_b), "Different test set sizes!"

    questions_a = [x["question"] for x in data_a]
    questions_b = [x["question"] for x in data_b]

    assert questions_a == questions_b, "Test samples are not aligned!"

    n = len(data_a)
    rng = np.random.default_rng(seed)

    differences = np.empty(n_bootstrap)

    for i in tqdm(range(n_bootstrap)):
        # Same indices for both methods
        indices = rng.integers(0, n, size=n)

        acc_a = calculate_accuracy(data_a, indices)
        acc_b = calculate_accuracy(data_b, indices)

        differences[i] = acc_a - acc_b

    return differences


# =========================
# Bootstrap for five runs
# =========================
all_differences = []

for run in range(1, N_RUNS + 1):

    data_a = load_json(METHOD_A_DIR / f"run{run}.json")
    data_b = load_json(METHOD_B_DIR / f"run{run}.json")

    differences = paired_bootstrap(
        data_a,
        data_b,
        n_bootstrap=N_BOOTSTRAP,
        seed=42 + run
    )

    all_differences.extend(differences)

    print(f"Run {run} completed.")

# =========================
# Combined Bootstrap CI
# =========================
all_differences = np.array(all_differences)

ci_lower, ci_upper = np.percentile(
    all_differences, [2.5, 97.5]
)

significant = (ci_lower > 0) or (ci_upper < 0)

print("\n========== Combined Paired Bootstrap ==========")
print(f"Total bootstrap samples: {len(all_differences)}")
print(f"95% Bootstrap CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
print(f"Statistically significant: {significant}")
