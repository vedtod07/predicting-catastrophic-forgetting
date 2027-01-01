# Predicting catastrophic forgetting

**Vedant Todi · IIT Roorkee · DSG BYOP 2026–27 · Open Track**

Can the first gradient on a new task tell us which previously correct answers will flip? This project tests a first-order forecast and investigates why it misses individual examples.

## Pilot findings

The Task A classifier got **4,961 of 5,000** held-out examples right. I tracked those same examples while training on B with fresh batches of 128, plain SGD and a learning rate of 0.01 (seed 42, 45° rotation). A flip is counted at each checkpoint independently, so recovered examples can leave the count.

| Updates | Predicted flips | Actual flips | Correctly flagged | Forecast AP | MIR AP | Initial margin AP |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 2 | 2 | 1.0000 | 0.0562 | 0.1909 |
| 5 | 40 | 18 | 16 | 0.6993 | 0.5469 | 0.3224 |
| 20 | 179 | 110 | 85 | 0.6676 | 0.6547 | 0.3200 |
| 50 | 457 | 270 | 225 | 0.6808 | 0.6439 | 0.3448 |

Average precision (AP) measures ranking quality. The flip counts use a zero-margin threshold. At 20 steps the forecast caught 85 of 110 flips but raised 94 false alarms.

**Why split the evaluation?** At step 50, 265 of 1,225 examples with conflicting labels flipped, compared with only 5 of 3,736 where both tasks agreed. MIR ranked better within each region, while the forecast ranked better overall. The pooled ordering includes comparisons across regions. Five collateral flips are too few to claim a reliable advantage.

## Reproduce the pilot

Use a Python environment with PyTorch 2.x. No dataset download or GPU is required. From the repository root, run each script as a separate process.

```bash
python -m pip install torch numpy pandas matplotlib scikit-learn
python task_geometry.py
python train_a.py
python forecast.py
python evaluate.py
python controls.py
python ranking.py
python learning_rate_pilot.py
```

| Script | Purpose and output |
|---|---|
| [task_a.py](task_a.py) | Optional 1,000-point exercise. Direction norm 1.0000, projection mean −0.0090 and sample standard deviation 1.0154. |
| [task_geometry.py](task_geometry.py) | Generate 20-dimensional Gaussian data and check label disagreement at 15°, 45° and 75°. |
| [train_a.py](train_a.py) | Fit the 20 → 64 → 64 → 1 ReLU model for 20 epochs. Saves `model_A.pth` and `task_A_training.png`. |
| [forecast.py](forecast.py) | Load the checkpoint, verify a Jacobian row and print predicted flips. |
| [evaluate.py](evaluate.py) | Train all layers on B and write `rerun.csv`. |
| [controls.py](controls.py) | Print frozen-feature residuals and counts of missed flips recovered with the true displacement. |
| [ranking.py](ranking.py) | Compare five rankings and produce `ranking_results.csv` and `forecast_comparison.png`. |
| [learning_rate_pilot.py](learning_rate_pilot.py) | Train a separate model with fresh samples and seed 2026. Write `pilot_rerun.csv`. |

The scripts reconstruct the notebook exercises. A clean end-to-end rerun is pending. Importing the geometry and forecast modules also runs their setup. Keep the original data draw order when using the saved checkpoint.

## What the forecast measures

For labels ±1, the signed margin is the label times the network logit. Let J be the matrix of initial margin gradients, g₀ the first B batch loss gradient, and η the learning rate.

- **P = m₀ + Jp** predicts margins before training, with p = −Tηg₀.
- **O = m₀ + Jd** uses the observed weight displacement d after training for diagnosis only.
- **A** contains the measured margins at the checkpoint.
- **A − P = D + R**, where D = O − P measures displacement error and R = A − O measures linearization error. Signed errors can cancel.

The one-step displacement check passed. With only the final affine layer trainable, the maximum absolute residual was 7.63 × 10⁻⁶. In the full model, replacing p with d recovered 43 of 45 missed flips at step 50. This count excludes any newly introduced errors.

## Recorded notebook outputs

- [Full-network counts and errors](results/pilot_45_fresh.csv)
- [Frozen control and missed flips](results/control_45_fresh.csv)
- [Regional AP for initial margin, predicted drop, forecast, temporary loss increase and linear probe](results/ranking_45_fresh.csv)
- [Separate learning-rate sweep](results/learning_rate_pilot.csv)

At 0.01 the separate pilot reduced B loss from 2.0077 to 1.0495 and forgot 4.67% of initially correct A examples after 50 steps. The original run forgot 5.44%. The sweep followed the exploratory run and used different samples and initialization.

## Repeated vs fresh batches

[Recorded checkpoints](results/dynamics_45.csv) · [Code](dynamics.py) · 45°, seed 42, learning rate 0.01

![Displacement error and direction share at measured checkpoints](results/dynamics_45.png)

Both schedules used the same first batch and forecast. By step 50, repeating 128 examples produced 309 flips versus 270 using 6,400 distinct examples. The fresh run matched the earlier margins at all four checkpoints within tolerance. The angle between predicted and actual displacement was 15.18° for repeated and 34.93° for fresh. These differ from the angles between individual gradients.

The squared distance splits into a length term and a direction term by the cosine rule. Direction accounted for 40.13% and 71.07% respectively at step 50. Step one has negligible total error, so shares are undefined. Lines connect recorded checkpoints. Shares describe parameter error, not percentages of missed flips.

After training A, run `python dynamics.py` for the reconstructed comparison. It writes dynamics_rerun.csv (pre-update gradient metrics and post-update displacement and validation metrics on the last 3,600 B examples) and oracle_rerun.csv. The latter includes regional breakdowns beyond the pooled results below. It separately substitutes the true length, direction or both and counts fixed and newly introduced errors. These substitutions require future information. Positive net means fewer mistakes.

## Which correction helps predict flips?

[32 recorded notebook rows](results/oracle_45.csv) across 4,961 initially correct examples. Each oracle uses information available only after training. The comparison keeps initial margin gradients fixed.

| Step 50 | Repeated AP | Repeated errors | Fresh AP | Fresh errors |
|---|---:|---:|---:|---:|
| Original | 0.9267 | 176 | 0.6808 | 277 |
| True length only | 0.9385 | 101 | 0.7091 | 195 |
| True direction only | 0.9819 | 138 | 0.9668 | 183 |
| Both | 0.9882 | 36 | 0.9906 | 33 |

Correcting direction gave the larger AP gain in both schedules. For fresh batches, that correction still used a displacement about 46% too long. It caught all 270 flips but raised 183 false alarms. With both corrections there were 25 false alarms and 8 misses. Of the original 45 misses, 43 were fixed and 2 remained. Six new misses bring the total to 8. Overall, 259 fixes minus 15 new errors reduced mistakes by 244.

These are single-seed diagnostics. A next test is to average gradients from independent B samples at the initial weights and evaluate on the same future training trajectory, reporting the additional data cost.

![Fresh batch oracle comparison](results/oracle_comparison.png)

## Next experiments

Run `python probe.py` after training A to test gradient averaging. The first step stays exact. For later steps, average the initial gradient with K−1 independent batches evaluated at the same starting weights. K=1 reproduces the original forecast. K=16 costs 1,920 additional labels. The script writes probe_rerun.csv. Results pending.

Repeat all three angles with five paired seeds and compare repeated versus fresh batches. Track B loss improvement alongside forgetting, including false alarms and errors introduced by the oracle correction.

## Reading

- [Jin and Ren (2024), What Will My Model Forget?](https://proceedings.mlr.press/v235/jin24d.html)
- [Aljundi et al. (2019), Online Continual Learning with Maximally Interfered Retrieval](https://arxiv.org/abs/1908.04742)

