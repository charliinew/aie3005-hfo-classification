# Data
Raw recordings are large and are not committed (see `.gitignore`).

## Main dataset: Omni-iEEG, HFO candidates
- **Reference:** C. Duan, Y. Zhang et al., *Omni-iEEG*, ICLR 2026, arXiv:2602.16072
- **Labelled candidates (main path):** https://huggingface.co/datasets/Omni-iEEG/Omni-iEEG,
  `derivatives/hfo_annotation/{train,test}/<edf_file>.parquet`, one file per recording; the
  `train` / `test` folders are the authors' official split.
  Each row is one candidate: `hfo_waveforms` (2000 samples, **2 s resampled to 1 kHz** by the
  authors), `artifact`, `spike`, `edf_file`, `detector`, `method`. About 350 MB for UCLA.
  At 1 kHz the Nyquist frequency is 500 Hz, so our bands stop at about 450 Hz (the proposal
  assumed 2 kHz recordings and 80-500 Hz).
  **Careful: `artifact = 1` means real HFO, `artifact = 0` means artefact.**
- **Metadata:** `derivatives/datasplit/final_split.csv` describes the main Omni-iEEG dataset
  (UCLA patients named `sub-openieegUCLAxx`). It does not list the `Pt*` files, so it is not a
  complete patient-to-file mapping for our 34 recordings (see issue #7).
- **Recordings (EDF, 2 kHz, optional):** https://huggingface.co/datasets/Dadaism6/Omni-iEEG-Raw-Event-EDF
  (54 files, 8.5 GB; UCLA = `Pt*` and `sub-UCLA*`)
- **Event-level annotations** (start / end samples, channel, label): not public. The EDF+
  annotations contain no HFO events, so the candidates cannot be located in the EDF files without
  them. Needed only for the optional 2 kHz path (issue #4)
- **Centre used:** UCLA only, so that all recordings come from the same machine
- **Acquisition system:** _to confirm with the authors_
- **Licence:** none declared on either Hugging Face dataset (checked 2 December 2026);
  _to confirm with the authors_
- **Download date:** 2 December 2026

## Download
```bash
python scripts/download_data.py          # UCLA annotation parquet files + final_split.csv (about 350 MB)
python scripts/download_data.py --edf    # also the 34 raw UCLA EDF recordings (about 7 GB)
python scripts/download_data.py --check  # label counts of the downloaded files
```

## Loading
```python
from hfo.data import load_ucla

X, meta = load_ucla()  # both official splits; load_ucla(split="train") for one
# X: (27589, 2000) float32, 2 s windows at 1 kHz
# meta: one row per window: recording, patient, group, split, detector, method,
#       artifact, spike, label (1 = real HFO, 0 = artefact), invalid
```
The candidate sits at the centre of its window: the strongest 80-450 Hz activity is a median of
3 ms (HFO with spike), 9 ms (HFO without spike) and 74 ms (artefact) from the centre (see
`notebooks/01_data_audit.ipynb`).

Content for UCLA, from the annotation files, before cleaning (checked against the downloaded
files on 2 December 2026: identical):

| | Count |
|---|---|
| Patients | 29 |
| Recordings | 34 (10 to 16 min each) |
| Candidates (STE, MNI, Hilbert detectors) | 27,589 |
| Artefact | 5,549 |
| HFO without spike | 6,748 |
| HFO with spike | 15,292 |

- 15 candidates have `artifact = 0` and `spike = 1`: counted as artefacts above.
- Per detector: STE 15,880, Hilbert 7,810, MNI 3,899.
- Official split: train 21 recordings (16,535 candidates), test 13 recordings (11,054 candidates).

Label mapping for the main task: artefact → 0, HFO (with or without spike) → 1.
For the optional extension: HFO with spike vs. HFO without spike.

## Splits
34 recordings for 29 patients: 5 patients have two recordings, and both must stay in the same set.
The authors' patient-to-file mapping is not public, but the electrode names give it: `Pt1` to `Pt5`
use the electrode groups of `sub-UCLA01` to `sub-UCLA05` (for example `DIA`, `DSP`, `IT`, `ST` for
`Pt2` and `sub-UCLA02`), and no other `Pt*` file shares an electrode name with a `sub-UCLA*` file.
The official split already keeps each of these pairs on the same side.

The split is fixed in `splits/ucla_split.json` (one line per recording: `patient`, `group`, `set`,
`fold`), made by `python scripts/make_split.py` (issue #7):
- **Test:** the authors' official test set (13 recordings, 12 patients), so results compare with the
  Omni-iEEG benchmark. It is larger than the 5 test patients of the proposal (40 % of candidates).
- **Folds:** the 17 patients of the official train set are cut into 4 patient folds with
  scikit-learn's `StratifiedGroupKFold`, stratified on montage group and label. Each montage group is
  in every fold.
- **Validation:** fold 0 (4 patients); folds 1 to 3 are the training set. Used for quick runs.
- **Choices and final model:** choices (band, hyperparameters, number of epochs, threshold) are made
  by cross-validation over the 4 folds, each fold in turn being the validation set, so that they rest
  on the 17 patients and not only on the 4 of fold 0. The threshold comes from the out-of-fold
  scores. The final model is then trained on the 17 patients (train and val) with these choices,
  and evaluated once on the test set.

```python
from hfo.data import get_split, load_ucla

X, meta = load_ucla()
meta = meta.join(get_split()[["set", "fold"]], on="recording")
X_train = X[meta["set"] == "train"]
```

| set | recordings | patients | candidates | artefacts | HFO ratio |
|---|---|---|---|---|---|
| train | 16 | 13 | 12,122 | 3,069 | 0.75 |
| val | 5 | 4 | 4,413 | 621 | 0.86 |
| test | 13 | 12 | 11,054 | 1,859 | 0.83 |

The HFO ratio differs between folds (0.64 to 0.86) because patients differ: `Pt29` alone holds 954
artefacts, a quarter of those in the official train set, and its fold (2) has the lowest ratio.

### First checks (before training, issue #6)
The proposal planned checks on event start and end samples (357 events longer than 1 s, 4 positions
with contradictory duplicate labels). They need the event-level files (issue #4), so they are
replaced by checks on the windows themselves, in `notebooks/01_data_audit.ipynb` (figures in
`docs/figures/audit_*.png`):
- [x] The candidate sits at the centre of its 2 s window (see Loading); artefacts less than HFOs
- [x] Duplicates: 1,732 windows are exact copies of another one (786 groups, mostly the same event
  found by two detectors). Their labels agree in bipolar and griddep recordings, but disagree in 284
  of the 348 groups of the sleep recordings, where all 745 MNI candidates are labelled HFO
- [ ] Ask the authors about the labels of the sleep MNI candidates
- [ ] Confirm the acquisition system and the data licence with the authors

## Cleaning
`hfo.data.clean(X, meta)` removes the windows whose labels are not reliable (see
`notebooks/01_data_audit.ipynb`, issue #6):
- the 745 MNI candidates of the sleep recordings: all labelled HFO, while STE labels the same
  windows as artefacts in 89 % of cases. They come from an older annotation
  (`data/csv/hiroki_old_annotation.csv`);
- then, among windows that are exact copies of each other (same event found by two detectors), the
  groups whose labels still disagree;
- and the extra copies, so that each event is kept once.

1,348 windows removed (4.9 %), 26,241 kept, of which 5,288 artefacts. The split does not change:
it is made per recording.

## Pre-processing
`python -m hfo.preprocess --band hfo` (and `--band broad`) loads and cleans the windows, filters
them, and writes `data/processed/X_<band>.npy` (26,241 x 1000, float32, about 100 MB) and
`data/processed/meta.parquet` (same rows). `--plot` draws the filter responses in
`docs/figures/filters_response.png`. Steps, per window (issue #8):
1. Notch at 180, 300 and 420 Hz (Q = 30): 60 Hz is already removed by the authors and the even
   harmonics are absent, but these three remain.
2. Butterworth band-pass, order 6: **hfo** 80-450 Hz or **broad** 4-450 Hz. Both filters are
   zero-phase (`sosfiltfilt`), and the upper edge stays below the 500 Hz Nyquist frequency. The
   broad band starts at 4 Hz, not 1 Hz: a 1 Hz filter rings for longer than the 0.5 s margin and
   adds up to 25 % of error in the kept second, against less than 1 % at 4 Hz.
3. Crop the central 1 s, after filtering, so that edge effects stay out.
4. Z-score each window on its own (no statistic shared between windows, so none from the test set).

```python
from hfo.data import get_split
from hfo.preprocess import load_processed

X, meta = load_processed("hfo")
meta = meta.join(get_split()[["set", "fold"]], on="recording")
```

## Time-frequency representations
`python -m hfo.tfr --plot` turns the pre-processed windows of both bands into images for the CNN 2D
(issue #14) and writes `data/processed/{stft,cwt}_{hfo,broad}.npy` (float16, about 200 MB each) and
`{stft,cwt}_{band}.json` (frequency axis); rows follow `meta.parquet`. About 20 s for the four.
- **Spectrogram (`stft`):** Hann window of 64 ms, hop 8 ms, log power in dB; 29 frequencies (0 to
  437.5 Hz, 15.6 Hz apart) x 126 frames. 64 ms holds several cycles of an 80 Hz oscillation and is
  about the length of an HFO, so the time and frequency resolutions are both usable; 32 ms would
  give 31 Hz bins, 128 ms would smear the events in time.
- **Scalogram (`cwt`):** complex Morlet wavelets of 6 cycles at 32 log-spaced frequencies over the
  band (80-450 Hz for `hfo`, 10-450 Hz for `broad`: below 10 Hz the wavelet is longer than the
  window), power averaged over 8 ms; 32 x 125. Short wavelets at high frequency, long ones at low
  frequency, where the STFT uses one window for all.
- Example per class: `docs/figures/tfr_examples.png`.

```python
from hfo.tfr import load_tfr

S, meta, freqs = load_tfr("cwt", "hfo")  # (26241, 32, 125)
```

## Optional second dataset: Falach et al., interictal spikes
- **Reference:** R. Falach et al., Scientific Data 11, 1354, 2024, doi.org/10.1038/s41597-024-04187-y
- **Data:** https://github.com/nemarDatasets/nm000360
- Expert-marked interictal discharges in short sleep iEEG excerpts, shared at 1 kHz
- Use only the 10 UCLA patients annotated on all intracranial channels
- Separate task, trained and tested on its own, **never mixed with the HFO data**
- Download (figshare archive of the authors, 272 MB, MD5 checked) and extraction to `data/raw/falach/`:
  `python scripts/download_falach.py`
- The 10 patients annotated on all channels are sub-16 to sub-25 (only ones with contacts beyond the
  3 most medial in `derivatives/*_events_interpretation.tsv`). `python -m hfo.spikes` cuts 1 s windows
  (notch 60-420 Hz, 4-450 Hz, z-score) on the referential channels: one per marked channel and spike,
  plus 5 random background windows per spike at least 1 s from any spike on that channel; test
  patients sub-19, sub-21, sub-25, leave-one-patient-out CV on the 7 others (`hfo.spikes.TEST`)

## Expected local layout
```
data/
  raw/
    omni-ieeg/     # UCLA annotation parquet files, final_split.csv, optional EDF
    falach/        # optional, spike dataset
  processed/       # extracted windows, features, time-frequency images
```
