# ECG Signal Denoising: PCA vs Kernel PCA

Implementation of ECG denoising based on the paper *ECG Signal Denoising using
Kernel PCA* (INTERCON 2017).

## Method

The experiment compares three denoising approaches on MIT-BIH Arrhythmia
Database signals.

| Method | Configuration |
|--------|---------------|
| DWT | 8-level Symlet, sqtwolog threshold |
| PCA | 5 principal components |
| KPCA | RBF kernel, 6 components, gamma=0.01 |

```mermaid
flowchart LR
    A[ECG signal] --> B[Wavelet preprocessing]
    B --> C[Add MA, EM or white noise]
    C --> D[Segment 311-sample windows]
    D --> E{Denoising}
    E --> F[DWT]
    E --> G[PCA]
    E --> H[KPCA]
    F & G & H --> I[MSE evaluation]
```

## Audit correction and engineering decisions

The first implementation computed the right amplitude factor for a target SNR
but divided the noise by it. That could make the injected noise inconsistent
with the reported 5 dB experiment. The current implementation multiplies by
the factor and measures the observed SNR from the resulting signal.

| Decision | Rejected alternative | Evidence and trade-off |
|----------|----------------------|------------------------|
| Test observed SNR at -5, 0, 5 and 20 dB | Trust the algebra without measuring the generated signal | `tests/test_signal_processing.py` checks the contract to numerical tolerance. |
| Tune on records 100/102/103/105 and evaluate on 111/116/122/205 | Select and report parameters on the same records | Reduces selection bias, but eight records are still too few for a clinical claim. |
| Keep fixed 311-sample windows only as a paper-comparison path | Call every fixed window a heartbeat | Preserves comparability while making the physiological limitation explicit. |
| Provide R-peak-aligned segmentation | Hide the alignment problem | Enables a stronger protocol when trusted annotations or a validated detector are available. |

Reviewer path: inspect `add_noise` and `calculate_snr_db` in `code_ecg.py`,
then the tests, the tuning-only record list in `grid_search_local.py`, and the
held-out benchmark loop in `main_ecg.py`.

## Data and evaluation contract

- Tuning records: 100, 102, 103, 105 (MIT-BIH)
- Held-out evaluation records: 111, 116, 122, 205 (MIT-BIH)
- Noise types: muscle artifact (MA), electrode motion (EM), white noise (WN)
- Target SNR: 5 dB, measured again after injection and written to the result row
- Metric: mean squared error (MSE)

## Reproduce the software checks

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The unit tests use synthetic arrays, require no network connection and verify
the corrected SNR contract, shape validation and R-peak window alignment.

## Run the full benchmark

```bash
python main_ecg.py
```

The first run downloads the selected MIT-BIH and Noise Stress Test records from
PhysioNet into the ignored `ecg_data/` directory. The benchmark writes one row
per held-out record and noise type to `outputs/benchmark_results.csv`, including
`target_snr_db`, `observed_snr_db` and the DWT/PCA/KPCA MSE values. It also
creates a comparison plot. Both data and output directories are ignored so
generated evidence is not confused with source code.

## Validation protocol and limitations

The noise multiplier is derived from signal and noise power and is applied by
multiplication. A unit test verifies the observed SNR for several target levels.
KPCA hyperparameters are tuned only on records 100/102/103/105 and reported on
disjoint records 111/116/122/205.

The 311-sample fixed windows are retained only for comparison with the source
method. They do not guarantee physiological beat alignment. The code also
provides `segment_heartbeats_rpeaks`, which should be preferred with trusted
annotations or a validated R-peak detector.

CI runs the offline unit-test contract on Python 3.12. Reproducing the full
scientific comparison additionally depends on the cited external records and
network availability. This repository is a signal-processing experiment, not
a diagnostic system or medical device.

## Repository map

```text
memoire_ecg/
|-- code_ecg.py             # Signal processing and denoising functions
|-- main_ecg.py             # Held-out DWT/PCA/KPCA benchmark
|-- grid_search_local.py    # Tuning-record-only hyperparameter search
|-- tests/                  # Offline numerical contracts
|-- .github/workflows/      # Python 3.12 CI
`-- requirements.txt
```

## References

- Paper: [ECG Signal Denoising through Kernel Principal Components](https://www.researchgate.net/publication/317729132_ECG_Signal_Denoising_through_Kernel_Principal_Components) (INTERCON 2017)
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/)
- [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/)
