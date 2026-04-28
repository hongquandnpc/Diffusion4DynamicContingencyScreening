# A Diffusion-based Generative Machine Learning Paradigm for Dynamic Contingency Screening

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A **diffusion-based generative model** for N-1 contingency screening in power systems, using the **load margin** as the primary metric. This work serves as a foundational step towards probabilistic contingency risk modeling and higher-level (N-k) contingency screening.

## Model Overview

![Diffusion Model Structure](Images/Diffusion_Contingency.png)

*Figure 1: Architecture of the proposed diffusion-based generative model for N-1 contingency screening in power systems.*
---

## Problem Statement

Traditional N-1 contingency analysis faces three key challenges:

- **Computational Limitations:** While modern hardware allows for periodic full-simulation N-1 contingency analysis, this approach is computationally intensive for N-k scenarios (k > 1) due to the exponential increase in contingency combinations, especially in the high-resolution dynamic context of power systems.

- **Physical vs. Practical Severity:** The practical severity is not exactly relevant to simulation results, which are only accounted for by physical violations.

- **System Uncertainty:** Power grids are increasingly stressed by multiple uncertain factors such as DERs integration, severe weather, etc. This uncertainty requires a probabilistic model rather than the currently deterministic models that form the basic platform of analytical software.

> This work bridges the gap — addressing the necessity of **probabilistic contingency risk modeling** in the dynamic and uncertain context of power systems.  
> A diffusion-based generative model is proposed for N-1 contingency screening using the **load margin criterion** as the primary metric.

---

## Repository Structure

```
Github/
├── README.md                   ← This file
├── diffusion_environment.yml   ← Conda environment specification
├── Case30/                     ← IEEE 30-bus system
│   ├── Sparsed_Diffusion_Contingency.ipynb
│   ├── utils.py
│   └── Data_born/
│       ├── Training_case30_1000samples_rng*.csv   (rng 0–11)
│       ├── Validating_case30_100samples_rng99.csv
│       ├── Testing_case30_100samples_rng100.csv
│       └── Testing_Lambda_case30_100samples_rng100.csv
└── Case118/                    ← IEEE 118-bus system
    ├── Sampling_Diffusion_Contingency_withGB.ipynb
    ├── Sampling_Sparsed_Diffusion_Contingency_withGB.py
    ├── Training_Sparsed_Diffusion_Contingency_withGB.py
    ├── utils.py
    └── Data_born/
        ├── Sparse_Training_case118_1000samples_rng*.csv   (rng 0–5)
        ├── Sparse_Testing_case118_100samples_rng100.csv
        ├── Sparse_Testing_case118_100samples_rng1000.csv
        ├── Sparse_Testing_Lambda_case118_100samples_rng100.csv
        └── Sparse_Testing_Lambda_case118_100samples_rng1000.csv
```

---

## Data Acquisition (Algorithm 1)

For each sample *i = 1, ..., N*:

1. **Initialize** the case study.
2. Randomly perturb load demand and connection matrix from base state **x_i**:
   - Load demand ~ *U*(0,1) scaled to **[0.5, 1.5]**
   - Connection matrix: select a **N−1 contingency** ~ Uniform{*lines*}
3. Run **Continuation Power Flow (CPF)** analysis.
4. **If converged:** extract *(max_λ)_i* and *y_i* (load demand at critical point + new connection matrix w.r.t. the N−1 contingency).  
   **Else:** discard the sample.
5. **Sort** the dataset by `max_λ` in ascending order.
6. **Select top 10%** samples with the lowest `max_λ`.
7. **Return** dataset {(x_1, y_1), ..., (x_n, y_n)} where n = 10% N.

### Input / Output Features

**x_i (Base operating condition):**
| Field | Description |
|---|---|
| `P_perturbed_i` | Diagonal matrix of P_net, perturbed at iteration i |
| `Q_perturbed_i` | Diagonal matrix of Q_net, perturbed at iteration i |
| `G_b` | Matrix of G – before drop-off |
| `B_b` | Matrix of B – before drop-off |
| `branch_status_perturbed_i` | Connection matrix – before drop-off |

**y_i (Critical point / target):**
| Field | Description |
|---|---|
| `P_critic` | P_net at the critical point (from CPF) |
| `Q_critic` | Q_net at the critical point (from CPF) |
| `G_ctig` | G matrix – after drop-off |
| `B_ctig` | B matrix – after drop-off |
| `branch_status_contig` | Connection matrix – after drop-off |
| `max_λ` | Load margin given PQ_perturbed_i + one line drop-off |

---

## Data Format

- Matrices are stored in **sparse format** (indices of non-zero values only) to reduce file size.
- Each sample encompasses matrices **concatenated vertically**.
- Training uses only the **top 10% smallest `max_λ`** samples from the randomly generated dataset.

> **Rationale:** Capturing a massive dataset that contains the precise worst-case scenario across all dynamic points is computationally intensive. The training goal therefore shifts from identifying the absolute global minimum of load margin to identifying scenarios that are **consistently among the most critical**.


![Data Acquisition Process](Images/Data_acquisition.png)

*Figure 2: Data acquisition process is illustrated for IEEE-30 case study.*

---

## Training: Novel Loss Function

### Problem with the Original DDPM Framework

The standard DDPM loss fails to converge on this problem:

$$\mathcal{L}_{t-1} \leftarrow \mathbb{E}_{q(\mathbf{x}_t | \mathbf{x}_0)} \left[ \| \hat{\epsilon}_\theta(\mathbf{x}_t, y, t) - \epsilon_t \|_2^2 \right]$$

**Reasons:**
- The input space is more intricate than a regular image.
- Fine-grained accuracy of each entry in a generated sample is required.

### Proposed Novel Loss

A novel loss is proposed that trains the model to learn the **discrepancy** between the original sample and the perturbed one, rather than added Gaussian noise:

$$\mathcal{L}_{t-1} \leftarrow \mathbb{E}_{q(\mathbf{x}_t | \mathbf{x}_0)} \left[ \| \xi_0 - \hat{\xi}_\theta(\mathbf{x}_t, \mathbf{x}_0, t) \|_2^2 \right]$$

where:
- $\xi_0 := \mathbf{x}_0^* - \mathbf{x}_0$ — the true discrepancy between target and base
- $\hat{\xi}_\theta(\mathbf{x}_t, \mathbf{x}_0, t) := \mathbf{x}_0^* - \hat{\mathbf{x}}_\theta(\mathbf{x}_t, \mathbf{x}_0, t)$ — the predicted discrepancy


![Diffusion Model Training Structure](Images/Diffusion_structure.png)

*Figure 3: The novel loss function that learns discrepancies rather than Gaussian noise guarantees the convergence.*

---

## Testing / Inference

### Sampling Process

Using the trained model to predict the discrepancy between *(x_i, ŷ_i)* across the entire timestep T, from t=T to t=0. At t=0, the most accurate generated sample *ŷ_i*, conditioned on *x_i*, is obtained via the **U-Net reverse diffusion process**.

### Evaluation Criterion

A generated N-1 contingency is considered **successful** if its load margin falls within the **top 50th percentile** of all possible N-1 scenarios (sorted by `max_λ`).

**Example:** IEEE-30 has 38 possible N-1 scenarios. They are sorted by load margin in ascending order. If line "1-2" is the 2nd most critical scenario and the model identifies it, its ranking is recorded as 2nd.

### Testing Procedure

For each test sample `x_i`:
```
repeat for each line j:
    Simulate the outage of line j
    run CPF → λ_j
    j += 1
until all possible N-1 are evaluated
```

Each test sample contains:  
`{P_base | Q_base | G_b | B_b | branch_base | P_critic | Q_critic | G_ctig | B_ctig | branch_contig | λ_1 | λ_2 | ... | λ_Ω}`, where Ω = all possible N-1 scenarios.

![Diffusion Model Sampling Process](Images/Diffusion_sampling.png)

*Figure 4: Sampling process using the trained diffusion model to generate critical N-1 contingency scenarios.*
---

## Model Architecture

- **Denoiser:** Conditional U-Net with **two separate encoder paths**:
  - Encoder for the **noised target** `x_target`
  - Encoder for the **conditioning base** `x_base` (no noise)
- **Bottleneck fusion:** `bottleneck(x_target) + timestep_embedding + bottleneck(x_base)`
- **Timestep embedding:** Sinusoidal positional embedding → linear projection
- **Diffusion:** Standard DDPM with linear variance schedule

### Key Hyperparameters

| Parameter | Value |
|---|---|
| Diffusion timesteps (T) | 1000 |
| β range | [1e-5, 1e-2] |
| Hidden dimension | 256 |
| Number of layers | 8 |
| Init features | 6 |
| Training batch size | 32 |
| Learning rate | 1e-4, 1-7 |
| Max epochs | 1,000,000 |
| Early stopping patience | 5,000 |
| P, Q scale factor | 100 (case30) 1000(case118) |
| Success threshold | Top 50% |

---
## Results and Discussion

### Case 30 Results

#### Model Performance

![Case 30 Evaluation Results](Images/Evaluation_Case30_better.png)

*Figure 5: Evaluation results for IEEE 30-bus system showing the rankings of critical N-1 contingencies compared to the top 50th percentile.*

#### Contingency Frequency Analysis

![Case 30 Frequency Analysis](Images/Freq_Case30_better.png)

*Figure 6: Frequency distribution of the rankings of generated-critical contingencies for IEEE 30-bus system.*

### Case 118 Results

#### Model Performance

![Case 118 Evaluation Results](Images/Evaluation_IEEE118.png)

*Figure 7: Evaluation results for IEEE 118-bus system showing the rankings of critical N-1 contingencies compared to the top 50th percentile.*

#### Contingency Frequency Analysis

![Case 118 Frequency Analysis](Images/Freq_IEEE118.png)

*Figure 8: Frequency distribution of the rankings of generated-critical contingencies for IEEE 118-bus system.*


The results demonstrate that the proposed diffusion-based model successfully identifies N-1 contingencies consistently among the top critical contingencies upon the primary metric of load margin. The model shows strong performance in the generation of contingencies by their load margins, with the majority of generated scenarios falling within the top 50th percentile of critical contingencies.


---

## Requirements

### Python Environment

Install the conda environment from the provided YAML:

```bash
conda env create -f diffusion_environment.yml
conda activate <env_name>
```

**Key dependencies:**
- Python 3.x
- PyTorch
- NumPy, Pandas, Matplotlib
- scikit-learn
- MATLAB Engine for Python (for CPF validation via MATPOWER 8.0)

### MATLAB / MATPOWER

- [MATPOWER 8.0](https://matpower.org/) is required for running CPF simulations during validation.

---

## Pre-trained Checkpoints

Pre-trained model checkpoints can be downloaded from:

> 🔗 https://1drv.ms/f/c/7ef3614d7e315f3c/IgAZ8jNJpkOmQpDHRjF5N29IAehNDRIeCnEde0wYolpLZD4?e=b2Og0L

Place checkpoints in a `checkpoint/` subfolder within each case directory:
- `Case30/checkpoint/best_checkpoint_case30_good.pth`
- `Case118/checkpoint/best_checkpoint_case118_good.pth`

---

## Case Studies

| Case | System | Buses | N-1 Scenarios (Ω) |
|---|---|---|---|
| Case30 | IEEE 30-bus | 30 | 38 |
| Case118 | IEEE 118-bus | 118 | 186 |

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@misc{tran2026diffusion,
  title     = {A Diffusion-based Generative Machine Learning Paradigm for Dynamic Contingency Screening},
  author    = {Tran, Q. and Muknahallipatna, S. S. and Duan, D. and Nguyen, N.},
  year      = {2026},
  month     = {April},
  eprint    = {2510.04470},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY},
  doi       = {10.48550/arXiv.2510.04470},
  url       = {https://arxiv.org/abs/2510.04470}
}
```

> Q. Tran, S. S. Muknahallipatna, D. Duan, and N. Nguyen, "A Diffusion-based Generative Machine Learning Paradigm for Dynamic Contingency Screening," Apr. 25, 2026, arXiv: arXiv:2510.04470. doi: [10.48550/arXiv.2510.04470](https://doi.org/10.48550/arXiv.2510.04470).

---

## License

This project is licensed under the [MIT License](LICENSE).

