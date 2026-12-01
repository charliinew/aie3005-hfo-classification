"""Automatic classification of HFO candidates in intracranial EEG.

Planned modules (one issue each, see the project board):
    data        loading of the Omni-iEEG UCLA candidates, labels, patient splits
    preprocess  notch and band-pass filtering, normalisation, windows
    features    band-power features for the baseline
    tf          time-frequency images (spectrogram, wavelet scalogram)
    models      CNN 1D and CNN 2D
    train       training loop
    evaluate    FAR, miss rate, EER, ROC, per-patient results
"""

__version__ = "0.1.0"

# Omni-iEEG annotation parquet files: each candidate is a 2 s window resampled to 1 kHz.
FS = 1000
WINDOW_SAMPLES = 2000
