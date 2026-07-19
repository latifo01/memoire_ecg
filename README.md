# ECG Signal Denoising: PCA vs Kernel PCA

Implementation of ECG denoising based on the paper *"ECG Signal Denoising using Kernel PCA"* (INTERCON 2017).

## Method

Compares three denoising approaches on MIT-BIH Arrhythmia Database signals:

| Method | Configuration |
|--------|---------------|
| DWT | 8-level Symlet, sqtwolog threshold |
| PCA | 5 principal components |
| KPCA | RBF kernel, 6 components, gamma=0.01 |

```mermaid
flowchart LR
    A[ECG Signal] --> B[Wavelet Preprocessing]
    B --> C[Add Noise<br/>MA/EM/WN]
    C --> D[Beat Segmentation<br/>311 samples]
    D --> E{Denoising}
    E --> F[DWT]
    E --> G[PCA]
    E --> H[KPCA]
    F & G & H --> I[MSE Evaluation]
```

## Data

- **Tuning records**: 100, 102, 103, 105 (MIT-BIH)
- **Held-out evaluation records**: 111, 116, 122, 205 (MIT-BIH)
- **Noise Types**: Muscle Artifact (MA), Electrode Motion (EM), White Noise (WN)
- **SNR**: 5 dB target, measured again after injection and written to the result table
- **Metric**: Mean Squared Error (MSE)

## Usage

```bash
pip install -r requirements.txt
python main_ecg.py
```

Results are saved to `outputs/benchmark_results.csv`.

## Validation protocol and limitations

The noise multiplier is derived from signal and noise power and is now applied
by multiplication. A unit test verifies the observed SNR for several target
levels. KPCA hyperparameters are tuned only on records 100/102/103/105 and
reported on disjoint records 111/116/122/205.

The `311`-sample fixed windows are retained only for comparison with the source
method. They do not guarantee physiological beat alignment. The code also
provides `segment_heartbeats_rpeaks`, which should be preferred with trusted
annotations or a validated R-peak detector. This repository is a signal
processing experiment, not a diagnostic or medical device.

```bash
pytest -q
```

## Project Structure

```
memoire_ecg/
├── code_ecg.py          # Signal processing and denoising functions
├── main_ecg.py          # Benchmark comparing DWT, PCA, KPCA
├── grid_search_local.py # Hyperparameter optimization
├── requirements.txt
└── outputs/
```

## References

- **Paper**: [ECG Signal Denoising through Kernel Principal Components](https://www.researchgate.net/publication/317729132_ECG_Signal_Denoising_through_Kernel_Principal_Components) (INTERCON 2017)
- MIT-BIH Arrhythmia Database: https://physionet.org/content/mitdb/
- MIT-BIH Noise Stress Test Database: https://physionet.org/content/nstdb/
