# Running-Maximum Reserve Risk Measures: Analytical Benchmark & Danish Replication

Reproduces the closed-form analytical results, Monte Carlo estimator validation,
and empirical Danish fire-insurance replication from the paper on running-maximum
reserve risk measures and capital allocation.

## Repository Structure

```
.
├── data/               # Data loading scripts; synthetic Danish proxy generator
├── src/                # Core implementations
│   ├── analytical.py   # Exp 1: closed-form D_g, inversions, Lambert W, Method 1/2
│   ├── monte_carlo.py  # Exp 2: path simulation, estimators, convergence
│   ├── danish_model.py # Exp 3: Danish data model, simulation, allocation
│   └── sensitivity.py  # Exp 4: six sensitivity scenarios
├── exp/                # Experiment scripts (call src)
│   ├── exp1_analytical.py
│   ├── exp2_monte_carlo.py
│   ├── exp3_danish_baseline.py
│   └── exp4_sensitivity.py
├── tests/              # pytest test suite
│   ├── test_analytical.py
│   ├── test_monte_carlo.py
│   ├── test_danish.py
│   └── test_sensitivity.py
├── results/            # Generated outputs (tables, plots)
│   └── RESULTS.md      # Summary of experiment findings
└── README.md
```

## Methodology

### Experiment 1 — Analytical Benchmarks
Reproduces closed-form Cramér–Lundberg formulas for:
- Distorted expected maximum deficit **D_g^(∞)(u)**
- Zero-reserve risk measure **ρ_g^(∞)(L) = D_g^(∞)(0)**
- Fixed-tolerance capital inversion (Example 3.6)
- Proportional-tolerance capital via Lambert W (Example 3.10)
- Method 1 two-line optimal allocation (Example 4.6)
- Dependence sensitivity benchmark (Example 4.7)

### Experiment 2 — Monte Carlo Estimator Validation
Validates plug-in simulation estimators:
- Running maxima of Cramér–Lundberg net-loss paths
- Ordered-sample and identity-distortion D̂_g estimators
- Numerical inversion for fixed- and proportional-tolerance capitals
- Convergence with increasing B

### Experiment 3 — Danish Empirical Replication
Replicates the paper's main empirical illustration using a calibrated synthetic
proxy for the Danish multi-line fire-loss dataset (Building, Contents, Profits).
> **Note:** The R `danishmulti` dataset is not available in Python; a calibrated
> synthetic proxy is generated matching the paper's reported statistics.

### Experiment 4 — Sensitivity Analysis
Six scenarios: Poisson count model, uniform timing, largest-event omission,
5% funding increase, independence stress, reverse-rank Profits coupling.

## Installation

```bash
pip install numpy scipy pandas matplotlib
```

All required packages are pre-installed in the container environment.

## Running Experiments

```bash
# Run all experiments
python exp/exp1_analytical.py
python exp/exp2_monte_carlo.py
python exp/exp3_danish_baseline.py
python exp/exp4_sensitivity.py

# Run tests
pytest tests/ -v
```

## Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| μ | 1.0 | Mean claim size (analytical) |
| λ | 0.5 | Poisson intensity (analytical) |
| c | 0.75 | Funding rate (analytical) |
| k | 0.5 | PH distortion exponent |
| R | 1/3 | Adjustment coefficient |
| λ̂ | ~190.4 | Danish annual count mean |
| α | ~49.0 | Mixed-Poisson shape |
| U_ref | ~81 M DKK | Reference reserve budget |

## Results

See `results/RESULTS.md` for a summary of all experiment findings and comparison
to paper benchmark values.
