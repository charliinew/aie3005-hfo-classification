# Automatic Classification of HFO Candidates in Intracranial EEG

AIE 3005: Signal Analysis and Representation · course project

**Team:** Charles Ignoux · Alexis Seymour
**Proposal:** [`proposal/AIE3005_project_proposal.pdf`](proposal/AIE3005_project_proposal.pdf) (27 November 2026)
**Board:** [GitHub Project](https://github.com/users/charliinew/projects/1) · **Workflow:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **Cluster:** [`docs/cluster.md`](docs/cluster.md)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Goal
In drug-resistant epilepsy, surgery depends on locating the brain tissue that generates seizures.
High-frequency oscillations (HFOs, roughly 80-500 Hz) in intracranial EEG (iEEG) are a candidate
marker of this tissue. Automatic detectors find them, but also return many false events.

Given a short single-channel window centred on an automatically detected candidate, we decide
whether it is a **real HFO (1)** or an **artefact (0)**. If time allows, real HFOs are further
separated into HFOs with and without a co-occurring spike.

The central question is **which representation of the signal works best**. We compare three models:

| Model | Input | Representation |
|---|---|---|
| Baseline | PSD, band-power features | logistic regression on the features |
| CNN 1D | filtered 1 s window | embedding = penultimate layer |
| CNN 2D | time-frequency image (spectrogram / wavelet) | embedding = penultimate layer |

## Pipeline
![Pipeline](docs/pipeline.svg)

Candidate → pre-processing → model → embedding → decision (score + threshold) → patient-wise
evaluation. The baseline feeds the decision stage directly.

## Data
Expert-labelled recordings shared by the authors of **Omni-iEEG** [1, 2], restricted to **one centre
(UCLA)** so that all recordings come from the same acquisition system. Counts from the annotation
files, before cleaning:

- **29 patients, 34 recordings**, sampled at 2 kHz
- **27,589 candidates** (STE, MNI and Hilbert detectors): 5,549 artefacts and 22,040 real HFOs
  (6,748 without spike, 15,292 with spike)

The labelled candidate windows are public (Omni-iEEG `derivatives/hfo_annotation`): 2 s per
candidate, resampled to 1 kHz by the authors. The raw 2 kHz EDF recordings are an option if the
event-level annotation files are available (issue #4).

Optional second dataset, for spikes only: Falach et al. [3], used as a separate task and never mixed
with the HFO data. Download notes and first checks are in [`data/README.md`](data/README.md).

## Method
- **Cleaning:** windows with unreliable labels are removed (1,348 of 27,589, see `data/README.md`).
- **Pre-processing:** notch filtering at 180, 300 and 420 Hz (60 Hz is already removed in the data),
  zero-phase band-pass filtering, a 1 s window centred on each candidate, per-window z-score.
- **Filtering study:** HFO band (80-450 Hz) versus a broader band (4-450 Hz) that keeps the slower
  spike waveform. The data are at 1 kHz, so bands stop below the 500 Hz Nyquist frequency.

## Training
One script for every neural model, configured by a YAML file in `configs/`:
```bash
python -m hfo.train --config configs/small_cnn1d_hfo.yaml --subset 0.05   # quick local check
python -m hfo.train --config configs/small_cnn1d_hfo.yaml --fold 2        # train on folds 0, 1, 3, validate on 2
python -m hfo.train --config configs/small_cnn1d_hfo.yaml --final --threshold 0.42
python -m hfo.train --config configs/cnn1d_hfo.yaml --cv          # 4 folds, then final model and test
```
- `--fold k` (default 0): train on the other folds, early stopping on the validation AUC of fold k.
- `--final`: train on the 17 non-test patients for `epochs` epochs, no validation, evaluate on the
  test set with the threshold from the CV folds.
- `--cv`: the 4 fold runs, threshold from their out-of-fold scores, final model trained for the
  median best epoch, one test evaluation; summary in `runs/<name>_cv_<time>/summary.json`.
- `--cv --seeds 0 1 2`: the same for each seed; `--resume` skips the seeds already done. The fold
  models also score the test set: their mean (fold ensemble) is evaluated with the same threshold.
- Batches of configs: `scripts/run_experiments.sh`, `scripts/make_grid.py` and
  `python -m hfo.aggregate`, see [`docs/cluster.md`](docs/cluster.md#experiment-queue).
- `task` in the config: `artefact` (default, real HFO vs artefact) or `spike` (real HFOs only, HFO
  with spike vs without spike, `configs/*_spike.yaml`).
- `input` in the config: `wave` (pre-processed 1 s window, CNN 1D) or `stft` / `cwt` (cached
  time-frequency images, CNN 2D; floored at -60 dB and z-scored per image).
- Weighted loss (artefacts weighted by the class ratio of the training set), fixed seed, device
  chosen automatically (cuda, mps, cpu).
- Each run writes `runs/<name>_<fold|final>_<time>/` (not committed): config, training history and
  curves, metrics (`hfo.evaluate`), per-patient table, scores, best weights.

Autoencoder (no labels, issue #21): `python -m hfo.autoencoder --band hfo` trains a 1D convolutional
autoencoder on the windows of the 17 CV patients and writes `runs/ae1d_<band>_<time>/` (latent of
every window, reconstruction error, weights).

Self-supervised contrastive encoder (no labels, issue #22): `python -m hfo.contrastive --band hfo`
trains the CNN 1D encoder with SimCLR (two augmented views per window) on the 17 CV patients and
writes the embedding of every window to `runs/simclr_<band>_<time>/`.

## Evaluation
- **Splits by patient:** the authors' official test set (12 patients), 4 patients for validation and
  13 for training, fixed in `splits/ucla_split.json` (see [`data/README.md`](data/README.md#splits)).
  Both recordings of a patient stay in the same set. Choices are made by cross-validation over the 4
  patient folds of the 17 non-test patients; the final model is trained on all 17 and tested once.
- **Class imbalance:** about 80% of candidates are real HFOs, so answering "HFO" every time already
  gives about 80% accuracy. Weighted losses or resampling, on the training set only.
- **Metrics:** false-alarm rate (artefact accepted as HFO), miss rate (real HFO rejected), equal error
  rate, ROC curve, precision and recall of the artefact class. Results reported per patient, and with
  cross-validation if time allows.

## Extensions (optional)
- HFO with spike vs. HFO without spike
- Autoencoder as an alternative representation
- Metric learning, self-supervised encoder
- Spike detection on the Falach data (separate task)

## Risks and limits
- **Scope:** only detector candidates are labelled. HFOs missed by all detectors cannot be measured,
  and unlabelled signal is not treated as certain background.
- **Label noise:** duplicates and unusual durations are checked before training.
- **Few patients:** results may vary with the split, hence per-patient results and, if time allows,
  cross-validation.

## Repository layout
- `proposal/`: project proposal (`AIE3005_project_proposal.pdf`, built from `proposal.html` with `sh proposal/build_pdf.sh`)
- `docs/`: pipeline diagram (`pipeline.svg`, generated by `make_diagram.py`)
- `data/`: dataset notes only; raw data is not committed (see `data/README.md`)
- `src/hfo/`: pre-processing, models, training and evaluation code (installable package)
- `tests/`: unit tests (run by CI on every PR)
- `scripts/`: data download and experiment runners
- `notebooks/`: exploration and demo notebooks
- `docs/`: cluster guide, figures

## References
1. C. Duan, Y. Zhang et al., *Omni-iEEG: A Large-Scale, Comprehensive iEEG Dataset and Benchmark for
   Epilepsy Research*, ICLR 2026, [arXiv:2602.16072](https://arxiv.org/abs/2602.16072).
2. Expert-annotated recordings:
   [huggingface.co/datasets/Dadaism6/Omni-iEEG-Raw-Event-EDF](https://huggingface.co/datasets/Dadaism6/Omni-iEEG-Raw-Event-EDF),
   with annotation files provided by the authors.
3. R. Falach et al., *Annotated interictal discharges in intracranial EEG sleep data and related machine
   learning detection scheme*, Scientific Data 11, 1354, 2024,
   [doi.org/10.1038/s41597-024-04187-y](https://doi.org/10.1038/s41597-024-04187-y).
   Data: [github.com/nemarDatasets/nm000360](https://github.com/nemarDatasets/nm000360).
