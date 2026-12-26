# Predicting catastrophic forgetting

DSG BYOP 2026–27 · Vedant Todi · IIT Roorkee

Can the first gradient on a new task predict which previously correct examples will flip? I will compare examples where the two labelling rules agree with those where they conflict.

## Task A sanity check

Run [task_a.py](task_a.py) in a Kaggle Python notebook with PyTorch. The cell samples 1,000 points in 20 dimensions. The projection onto an independent unit direction should have mean zero and standard deviation one.

Observed in the initial exercise (seed 42): norm 1.0000, mean -0.0090, sample standard deviation 1.0154. These describe the inputs only.

## Next
Rotate the normal through 15, 45 and 75 degrees. Then train a 20–64–64–1 ReLU network and evaluate forgetting at 1, 5, 20 and 50 SGD updates.
