# PGVT: physics-guided virtual-sample training

Code of the paper *Physics-guided virtual-sample training for improving the extrapolation
performance of chiller COP prediction* (Namki Kim and Sunghyun Sim).

The repository contains the data preprocessing, the 15 extrapolation scenarios, the proposed method
(PGVT) and the nine comparison models of the main results table (Table 4 of the paper), and the
script that assembles the table from the finished runs.

## Method in short

![Overview of PGVT](figures/Figure_1.png)

*Overview of PGVT (Figure 1 of the paper).*

PGVT trains one multilayer perceptron with three loss terms (Section 3 of the paper),

    L = L_data + λ_v · L_virtual + λ_p · L_phys        (λ_v = 0.0005, λ_p = 1)

* **Measured-data loss** `L_data`: mean squared error on the measured training data.
* **Virtual-sample loss** `L_virtual`: weighted squared error on N = 1,024 virtual samples.
  * The virtual inputs are sampled uniformly from the input region Ω, which is defined by the
    minimum and the maximum of each input over all 35,641 samples. A candidate is kept when its
    distance to the nearest training sample in the standardized coordinates exceeds δ = 0.15.
  * The virtual labels are computed with the Gordon–Ng (GN) model fitted to the training data.
  * Each virtual sample has a sample weight p_j that is inversely proportional to an approximate
    uncertainty measure v_j, and the weights sum to one. The measure combines the residual of the
    GN model on the training data, the leverage in the GN regression equation and the variance of
    the GN prediction when the model is refitted without the lowest or the highest 25% of the
    training samples of one input.
* **Physics loss** `L_phys`: penalties at 512 collocation points that are sampled anew from Ω at
  every epoch. A penalty is imposed when the COP increases with the cooling water inlet temperature
  T_cw,in, when the second derivative of the COP with respect to the cooling capacity Q_e is
  positive, and when the COP is below 1 or above the Carnot COP.

The sample weights p_j set the relative contributions of the individual virtual samples, and the
virtual-sample loss coefficient λ_v scales the virtual-sample loss as a whole relative to the
measured-data loss.

The network has three hidden layers of 128 nodes with the SiLU activation function. It is trained
with Adam in full batch for 1,000 epochs at a learning rate of 0.001, and the parameters at the
epoch with the lowest validation RMSE are saved.

Ω contains the input range of the test data, but the test COP is not used in fitting the GN model,
in generating the virtual labels or in training the network. No manufacturer performance data or
external performance curves are used.

## Names in the code

| Paper | Code |
|---|---|
| virtual-sample loss coefficient λ_v | `lambda_v` (option `--lambda_v` of `run/pgvt.py`) |
| approximate uncertainty measure v_j | `sigma` = √v_j |
| sample weight p_j | `p` |
| Q_e, T_chw,out, T_cw,in | `Qe_kW`, `TEO_C`, `TCI_C` (`Qe`, `TEO`, `TCI` in the scenario names) |

## Repository layout

```
.
├── pgvt/                 core package
│   ├── data.py           samples of a scenario, standardization
│   ├── model.py          MLP, input-convex network (ICNN-PGNN)
│   ├── physics.py        collocation points and physics loss of PGVT
│   ├── gn.py             GN model, virtual inputs
│   ├── weights.py        virtual labels, approximate uncertainty measure and sample weights
│   ├── baselines.py      physics terms of ICNN-PGNN, TS-PINN and Carnot-PINN, design matrix of MP
│   └── metrics.py, paths.py, saveart.py
├── prepare/              01 preprocess the RP-1043 files -> 02 steady-state operating points of
│                         normal operation -> 03 scenarios -> 04 gather the samples within ±1%
│                         -> 05 scenario roles of the gathered samples
├── run/                  one script per model (see the table below)
├── results/main_table.py Table 4 from the finished runs
├── figures/Figure_1.png  overview of PGVT (Figure 1 of the paper)
├── data/                 RP-1043 files go here (not redistributed, see data/README.md)
└── output/               run folders: output/<model>/<scenario>/s<seed>/
```

## Installation

Python 3.11 with the packages in `requirements.txt` (PyTorch 2.x, a GPU is used when available and
the CPU otherwise):

```
pip install -r requirements.txt
```

## Data

The ASHRAE RP-1043 dataset is not included. Obtain the dataset from ASHRAE, copy the test files to
`data/raw/ASHRAE_RP-1043/Chiller Data/` (see `data/README.md`) and run, from the repository root,

```
python prepare/01_preprocess_rp1043.py
python prepare/02_make_steady_normal.py
python prepare/03_make_splits.py
python prepare/04_make_gathered_datasets.py
python prepare/05_make_gathered_splits.py
```

This produces the 486 steady-state operating points of normal operation, the 35,641 samples (the
operating points together with the measured samples in which all three inputs lie within ±1% of an
operating point) and the role (train / val / test) of every sample in the 15 scenarios. The data
are split by operating point, so the samples that belong to one operating point are assigned
together.

The scenarios are named `Q_<variable>_<split>`. The variable is `Qe`, `TEO` or `TCI` (Q_e,
T_chw,out or T_cw,in) and the split is `q1_up`, `half_up`, `mid_out`, `half_dn` or `q3_dn` (Q1 up,
Half up, Mid out, Half down or Q3 down in Table 2 of the paper).

## Models of Table 4

All scripts run the 15 scenarios with ten random seeds (42–51) and skip runs whose `metrics.json`
already exists, so an interrupted grid can be resumed. MP has no stochastic element and is fitted
once per scenario.

The comparison models use the network structure, the number of training epochs, the learning rate
and the coefficient of the physics loss specified for each model. The seven neural network
comparison models other than PI-WGAN are trained in full batch and with batch sizes of 8, 16, 32,
64, 128 and 256, and `results/main_table.py` keeps the batch size with the best mean rank of the
test MAPE over the 15 scenarios. The same rule selects the physics coefficient of PI-WGAN from
{0.2, 1, 10, 32}. The second column gives the command of the full protocol, and the third column
gives the command that runs only the setting selected in the paper.

| Model (paper) | full protocol | selected setting only | output folder |
|---|---|---|---|
| PGVT (proposed) | `python run/pgvt.py` | same | `PGVT` |
| MP | `python run/mp.py` | same | `MP` |
| MLP | `python run/nn_batch_grid.py --models MLP` | `... --models MLP --bs 8` | `MLP_b008` |
| ICNN-PGNN | `python run/nn_batch_grid.py --models ICNN-PGNN` | `... --bs 256` | `ICNN-PGNN_b256` |
| TS-PINN | `python run/nn_batch_grid.py --models TS-PINN` | `... --bs 16` | `TS-PINN_b016` |
| Carnot-PINN | `python run/nn_batch_grid.py --models Carnot-PINN` | `... --bs 256` | `Carnot-PINN_b256` |
| MonoPINN | `python run/monopinn.py` | `python run/monopinn.py --final_bs 0` | `MonoPINN_bfull` |
| E-ANN | `python run/eann.py` | `python run/eann.py --bs 0` | `E-ANN_bfull` |
| Hybrid TL | `python run/hybrid_tl.py` | `python run/hybrid_tl.py --bs 32` | `Hybrid-TL_b032` |
| PI-WGAN | `python run/piwgan.py` | `python run/piwgan.py --lam 32` | `PI-WGAN_lam32` |

`run/nn_batch_grid.py` calls `run/train_nn.py` once per run, and `run/train_nn.py` can also be
called directly for one model, scenario and seed. Each run folder receives `metrics.json`
(validation and test RMSE, MAE, MAPE, R2 and the settings), `pred_test.csv` (inputs, measured and
predicted COP of the test data) and `best_model.pth` (model state and scalers). PGVT also writes
`virtual_samples.csv` (inputs, virtual label, `sigma` and sample weight `p` of every virtual
sample).

## Table 4

```
python results/main_table.py
```

reads all finished runs, selects the setting of each model, and writes
`output/main_table_mape.csv` and `output/main_table_r2.csv` (15 scenarios × 10 models, with the
rows Avg and Rank of Table 4) and `output/main_table_selection.csv` (mean rank of every setting).
For the MAPE, it also prints the Friedman test and the Wilcoxon signed-rank tests of PGVT against
each comparison model with the Holm correction. The script prints two-sided p-values, whereas
Section 4.5 of the paper reports the one-sided test for the MAPE and R2.

## Notes

* The data and output folders can be relocated with the environment variables `PGVT_DATA` and
  `PGVT_OUTPUT`.
* The study ran on Windows 11 with Python 3.11.14, PyTorch 2.9.1 and CUDA 12.8. Results on another
  platform may differ in the last digits because of floating-point differences between devices.
* The comparison models are implementations adapted to the inputs, the output and the constraints
  of this study (Section 4.3 of the paper).
* E-ANN and Hybrid TL generate their virtual samples from external performance curves or
  manufacturer performance information. This information is not used in this study, so their
  virtual labels are generated with the GN model fitted to the training data, as in PGVT
  (Section 4.3 of the paper).

## License

The code is released under the MIT License (see `LICENSE`). The ASHRAE RP-1043 data are subject to
the license of ASHRAE. `figures/Figure_1.png` is a figure of the paper and is not covered by the
MIT License.
