# Data
Raw recordings are large and are not committed (see `.gitignore`).

## Main dataset: Omni-iEEG, HFO candidates
- **Reference:** C. Duan, Y. Zhang et al., *Omni-iEEG*, ICLR 2026, arXiv:2602.16072
- **Recordings (EDF):** https://huggingface.co/datasets/Dadaism6/Omni-iEEG-Raw-Event-EDF
- **Annotations:** files provided by the authors (event start / end samples, channel, label)
- **Centre used:** UCLA only, so that all recordings come from the same machine
- **Acquisition system:** _to confirm with the authors_
- **Licence:** _to confirm with the authors_
- **Download date:** _to fill_

Content for UCLA, from the annotation files, before cleaning:

| | Count |
|---|---|
| Patients | 29 |
| Recordings | 34 (2 kHz) |
| Candidates (STE, MNI, Hilbert detectors) | 27,589 |
| Artefact | 5,549 |
| HFO without spike | 6,748 |
| HFO with spike | 15,292 |

Label mapping for the main task: artefact → 0, HFO (with or without spike) → 1.
For the optional extension: HFO with spike vs. HFO without spike.

Splits are made by patient with the authors' patient-to-file mapping, so both recordings of a
patient stay in the same set.

### First checks (before training)
- [ ] Load the recordings and check that event start and end samples match the signal
- [ ] Review the 357 events longer than 1 s
- [ ] Review the 4 positions with contradictory duplicate labels
- [ ] Confirm the acquisition system and the data licence with the authors

## Optional second dataset: Falach et al., interictal spikes
- **Reference:** R. Falach et al., Scientific Data 11, 1354, 2024, doi.org/10.1038/s41597-024-04187-y
- **Data:** https://github.com/nemarDatasets/nm000360
- Expert-marked interictal discharges in short sleep iEEG excerpts, shared at 1 kHz
- Use only the 10 UCLA patients annotated on all intracranial channels
- Separate task, trained and tested on its own, **never mixed with the HFO data**

## Expected local layout
```
data/
  raw/
    omni-ieeg/     # UCLA EDF recordings + annotation files
    falach/        # optional, spike dataset
  processed/       # extracted windows, features, time-frequency images
```
