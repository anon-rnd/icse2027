## Artifact overview

This replication package contains the scripts, environment files, and result artifacts needed to inspect and reproduce the experiments reported in the paper.

| Artifact                                                                | Description                                                                                                                                                                      |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `README.md`                                                             | Describes the artifact contents, environment setup, smoke test, full dataset collection, experiment execution, and supplement generation.                                        |
| `pixi.toml`                                                             | Defines the main Pixi environment used for the experiments.                                                                                                                      |
| `pixi.lock`                                                             | Records the resolved Pixi dependency versions used in the artifact environment.                                                                                                  |
| `requirements-pip.txt`                                                  | Lists the additional PyTorch/CUDA packages installed via pip.                                                                                                                    |
| `scripts/build_arch_dataset.py`                                         | Mines first-parent histories, extracts package-dependency graph snapshots, computes architecture metrics, and stores Java-only commit diffs.                                     |
| `scripts/embed_codebert_diffs.py`                                       | Generates CodeBERT embeddings for the Java commit diffs using `microsoft/codebert-base` as a frozen feature extractor.                                                           |
| `scripts/baseline_arch_regressions.py`                                  | Runs the regression experiments for next-state metric prediction and delta prediction.                                                                                           |
| `scripts/baseline_arch_classifier.py`                                   | Runs the architecture-impact classification experiments with architecture metrics, diff metrics, CodeBERT features, PCA, class balancing, and validation-based threshold tuning. |
| `scripts/run_all_experiments.py`                                        | Executes the main regression and classification experiment suite used for the paper.                                                                                             |
| `scripts/run_threshold_sensitivity.py`                                  | Repeats the classification experiments under alternative architecture-impact thresholds.                                                                                         |
| `scripts/dataset_stats_table.py`                                        | Produces dataset-level summary statistics such as sample counts, split sizes, positive-label ratios, and maximum diff sizes.                                                     |
| `scripts/analyze_empty_diffs.py`                                        | Checks and summarizes commits with empty Java diffs.                                                                                                                             |
| `scripts/make_supplements.py`                                           | Generates the human-readable `full_results.txt` supplement from a run directory.                                                                                                 |
| `runs/20260625_155301_first_parent_auto_codebert_pca_var_0_9_balanced/` | Contains the final main experiment run used for the paper, including machine-readable result files and `full_results.txt`.                                                       |
| `runs/threshold_sensitivity/`                                           | Contains the threshold-sensitivity results reported in the paper.                                                                                                                |

The cloned subject repositories and generated datasets are not included in full; they can be reconstructed from the public GitHub repositories using the dataset collection commands below.

## Environment setup

The project uses Pixi for the main Python environment. The environment was tested on Linux x86_64 with Python 3.12.

### 1. Install Pixi

Follow the installation instructions at:

https://pixi.sh

### 2. Clone the repository

```bash
git clone https://github.com/anon-rnd/icse2027.git
cd icse2027
```

### 3. Create the Pixi environment

```bash
pixi install
```

This installs the dependencies specified in `pixi.toml` / `pixi.lock`, including NumPy, scikit-learn, NetworkX, Transformers, XGBoost, LightGBM, tqdm, and GitPython.

### 4. Install additional pip packages

Some PyTorch packages were installed via pip. Install them with:

```bash
pixi run python -m pip install -r requirements-pip.txt
```

The `requirements-pip.txt` file contains the PyTorch CUDA 12.8 packages used for the experiments.

### 5. Verify the installation

Run:

```bash
pixi run python - <<'PY'
import importlib.metadata as md
import torch

packages = [
    "networkx",
    "numpy",
    "scikit-learn",
    "tqdm",
    "torch",
    "transformers",
    "xgboost",
    "lightgbm",
]

for package in packages:
    print(f"{package}=={md.version(package)}")

print("CUDA available:", torch.cuda.is_available())
PY
```

The expected package versions in the artifact environment are approximately:

```text
networkx==3.6.1
numpy==2.4.6
scikit-learn==1.9.0
tqdm==4.68.2
torch==2.11.0+cu128
transformers==5.12.1
xgboost==3.2.0
lightgbm==4.6.0
```

CUDA is not strictly required for reproducing the pipeline, but GPU acceleration may be needed to reproduce the neural model experiments in reasonable time.

### 6. Small JUnit testrun
#### Build the dataset
```bash
pixi run python scripts/build_arch_dataset.py \
  --repo https://github.com/junit-team/junit-framework.git \
  --out dataset-smoke/junit-framework \
  --java-diff-only \
  --max-commits 300
```

#### Embeddings
```bash 
pixi run python scripts/embed_codebert_diffs.py \
  --dataset dataset-smoke/junit-framework
```

#### Run the regression
```bash
mkdir -p runs/smoke_junit

pixi run python scripts/baseline_arch_regressions.py \
  --dataset dataset-smoke/junit-framework \
  --json-out runs/smoke_junit/regression.json
```

#### Run the classifier
```bash
pixi run python scripts/baseline_arch_classifier.py \
  --dataset dataset-smoke/junit-framework \
  --balance-classes \
  --pca-variance 0.9 \
  --json-out runs/smoke_junit/classifier.json
```

### 7. Reproduce the full dataset collection

The paper uses seven Java repositories: Spring, Hibernate, Jenkins, Netty, Maven, JUnit, and Ghidra. The following commands rebuild the first-parent architecture-evolution datasets from the original GitHub repositories.

Make sure you are in the scripts directory.

```bash
mkdir -p ../dataset

pixi run python build_arch_dataset.py \
  --repo https://github.com/spring-projects/spring-framework.git \
  --out ../dataset/spring-framework \
  --java-diff-only

pixi run python build_arch_dataset.py \
  --repo https://github.com/hibernate/hibernate-orm.git \
  --out ../dataset/hibernate \
  --java-diff-only

pixi run python build_arch_dataset.py \
  --repo https://github.com/jenkinsci/jenkins.git \
  --out ../dataset/jenkins \
  --java-diff-only

pixi run python build_arch_dataset.py \
  --repo https://github.com/netty/netty.git \
  --out ../dataset/netty \
  --java-diff-only

pixi run python build_arch_dataset.py \
  --repo https://github.com/apache/maven.git \
  --out ../dataset/maven \
  --java-diff-only

pixi run python build_arch_dataset.py \
  --repo https://github.com/junit-team/junit-framework.git \
  --out ../dataset/junit-framework \
  --java-diff-only

pixi run python build_arch_dataset.py \
  --repo https://github.com/NationalSecurityAgency/ghidra.git \
  --out ../dataset/ghidra \
  --java-diff-only
```

This step clones each repository, traverses the first-parent history, extracts package-dependency graph snapshots, computes architecture metrics, and stores Java-only commit diffs. Depending on hardware and network speed, this step can take a long time.

### 8. Generate CodeBERT embeddings for the full datasets

After dataset collection, generate semantic diff embeddings for all repositories:

```bash
for repo in spring-framework hibernate jenkins netty maven junit-framework ghidra
do
  pixi run python scripts/embed_codebert_diffs.py \
    --dataset dataset/${repo}
done
```

This step uses `microsoft/codebert-base` as a frozen feature extractor. GPU acceleration is recommended but not required. Empty Java diffs are represented by zero vectors. Very large diffs are truncated according to the procedure described in the paper.

### 9. Reproduce the main experiments

The repository list and default experimental settings used for the paper are defined in `scripts/run_all_experiments.py`.

Run the full regression and classification experiment suite with:

```bash
pixi run python scripts/run_all_experiments.py \
  --pca-variance 0.9 \
  --balance-classes
```

The paper results were generated with PCA retaining 90% of the variance in the training split and class balancing enabled for the classification models.

The final run included in this replication package is:

```text
runs/20260625_155301_first_parent_auto_codebert_pca_var_0_9_balanced
```

### 10. Reproduce the threshold-sensitivity analysis

The threshold-sensitivity analysis reported in the paper can be reproduced with:

```bash
pixi run python scripts/run_threshold_sensitivity.py
```

The included sensitivity results are stored in:

```text
runs/threshold_sensitivity
```

### 11. Generate the human-readable supplement

To regenerate the human-readable result overview for the included final run, execute:

```bash
pixi run python scripts/make_supplements.py \
  runs/20260625_155301_first_parent_auto_codebert_pca_var_0_9_balanced
```

This creates or updates:

```text
runs/20260625_155301_first_parent_auto_codebert_pca_var_0_9_balanced/full_results.txt
```

The generated file summarizes the regression results, classification results, PCA settings, retained PCA dimensions, threshold tuning, and other result files contained in the run directory.
