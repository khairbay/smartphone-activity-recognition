# Smartphone activity recognition

CSCI 494 Deep Learning · Fall 2026 · Group 03

Koldas Khairbay, Ramazan Berik, Daryn Izbassarov, Alizhan Karaman and Adlet Dautbek

[Open the notebook in Colab](https://colab.research.google.com/github/khairbay/smartphone-activity-recognition/blob/main/HAR.ipynb) · [IEEE report](report/report.pdf) · [LaTeX source](report/report.tex)

How much of a 2.56-second sensor window needs to stay in order for a model to recognize the activity? The notebook compares intact windows with permutations of individual timesteps and blocks of 8, 16 and 32 samples. It also compares logistic regression and an MLP on identical input matrices.

## Reproduce the experiments

In Colab, select a GPU runtime and run all cells. The notebook contains the complete experiment and analysis. It downloads and verifies the official [UCI HAR archive](https://doi.org/10.24432/C54S4K). An interrupted download can be retried by removing `har.zip`.

For a local run, use Python 3.13 in a fresh virtual environment. The reference run used PyTorch 2.8.0 with CUDA 12.6 on an NVIDIA RTX 3050 Laptop GPU. Install the matching PyTorch build for your hardware before installing the remaining dependencies. CPU execution is supported.

```sh
python -m pip install -r requirements.txt
python experiment.py
python analyze.py
```

To regenerate tables and plots from the published predictions, run only `python analyze.py`. Training overwrites the files in `results/`. To build the paper, run `tectonic report.tex` from the `report` directory. The paper uses the figures in `../results/`.

## Reading the results

- `tuning.csv` and `curves.csv` record validation selection and epoch histories. Both sequence models use the same three candidate rates with seed 0. The winning setting runs with two additional seeds. Checkpoints are selected on validation macro F1.
- `predictions.npz` contains true labels, subject IDs and predictions in official test order. Keys use `model:seed:training_block:test_block`. A block of 128 is the intact window and 1 is a timestep permutation. The same indexed permutations are used for both architectures.
- `scores.csv`, `classes.csv`, `subjects.csv` and `confusion.csv` give per-run results. Confusion matrices use actual classes as rows. `paired_activity.csv` and `paired_subject.csv` report CNN minus LSTM differences on intact data.
- `coefficients.csv` gives standardized logistic coefficients in original feature order with zero-based indices. The `omit-` runs refit the model after removing one family. Gravity and angles include all feature names containing Gravity or gravity. Gravity means cover only the three axis means. Frequency, jerk and gyroscope use the f prefix, Jerk and Gyro respectively.

The original dataset is credited to its creators in the [UCI repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The saved test labels and subject IDs come from that dataset.
