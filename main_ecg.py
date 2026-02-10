import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from code_ecg import (
    download_physionet_record, load_ecg_signal, preprocess_signal,
    load_noise_signal, add_noise, segment_heartbeats,
    denoise_pca, denoise_kpca, denoise_dwt, reconstruct_signal,
    calculate_mse, calculate_rmse
)

# Paper configuration
PAPER_RECORDS = ['100', '102', '103', '105', '111', '116', '122', '205']
NOISE_TYPES = ['ma', 'em', 'wn']
SNR_DB = 5


def run_benchmark():
    """Run benchmark comparing DWT, PCA, and KPCA methods (paper Table I)."""
    results = []

    for record_name in PAPER_RECORDS:
        record_path = download_physionet_record('mitdb', record_name)
        signal_data, fs = load_ecg_signal(record_path)
        clean_signal = preprocess_signal(signal_data, fs)
        clean_beats = segment_heartbeats(clean_signal, fs)
        clean_flat = reconstruct_signal(clean_beats)

        for noise_type in NOISE_TYPES:
            noise_data = load_noise_signal(noise_type)[:len(clean_signal)]
            noisy_signal = add_noise(clean_signal, noise_data, SNR_DB)
            noisy_beats = segment_heartbeats(noisy_signal, fs)
            noisy_flat = reconstruct_signal(noisy_beats)

            # DWT denoising (operates on full signal)
            dwt_denoised = denoise_dwt(noisy_flat)
            dwt_mse = calculate_mse(clean_flat, dwt_denoised[:len(clean_flat)])

            # PCA denoising (5 components as in paper)
            pca_denoised = reconstruct_signal(denoise_pca(noisy_beats, n_components=5))
            pca_mse = calculate_mse(clean_flat[:len(pca_denoised)], pca_denoised)

            # KPCA denoising (6 components, RBF kernel, gamma=0.01 as in paper)
            kpca_denoised = reconstruct_signal(denoise_kpca(noisy_beats))
            kpca_mse = calculate_mse(clean_flat[:len(kpca_denoised)], kpca_denoised)

            results.append({
                'record': record_name,
                'noise': noise_type,
                'dwt_mse': dwt_mse,
                'pca_mse': pca_mse,
                'kpca_mse': kpca_mse
            })

            print(f"{record_name}\t{noise_type}\t{dwt_mse:.2f}\t{pca_mse:.2f}\t{kpca_mse:.2f}")

    return pd.DataFrame(results)


def plot_denoising_comparison(record_name='103', noise_type='ma'):
    """Generate comparison plot for a specific record (paper Fig. 3)."""
    record_path = download_physionet_record('mitdb', record_name)
    signal_data, fs = load_ecg_signal(record_path)
    clean_signal = preprocess_signal(signal_data, fs)

    noise_data = load_noise_signal(noise_type)[:len(clean_signal)]
    noisy_signal = add_noise(clean_signal, noise_data, SNR_DB)

    noisy_beats = segment_heartbeats(noisy_signal, fs)
    clean_beats = segment_heartbeats(clean_signal, fs)

    # Denoise with each method
    dwt_denoised = denoise_dwt(noisy_signal)
    pca_denoised = reconstruct_signal(denoise_pca(noisy_beats, n_components=5))
    kpca_denoised = reconstruct_signal(denoise_kpca(noisy_beats))

    # Plot first 1000 samples
    n = 1000
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))

    axes[0].plot(clean_signal[:n])
    axes[0].set_title(f'Clean ECG (Record {record_name})')
    axes[0].set_ylabel('Amplitude')

    axes[1].plot(noisy_signal[:n])
    axes[1].set_title(f'Noisy Signal ({noise_type.upper()}, SNR={SNR_DB}dB)')
    axes[1].set_ylabel('Amplitude')

    axes[2].plot(pca_denoised[:n])
    axes[2].set_title('PCA Denoised (5 components)')
    axes[2].set_ylabel('Amplitude')

    axes[3].plot(kpca_denoised[:n])
    axes[3].set_title('KPCA Denoised (RBF, 6 components)')
    axes[3].set_xlabel('Samples')
    axes[3].set_ylabel('Amplitude')

    plt.tight_layout()
    plt.savefig(f'outputs/comparison_{record_name}_{noise_type}.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    print("Record\tNoise\tDWT_MSE\tPCA_MSE\tKPCA_MSE")
    print("-" * 50)
    df = run_benchmark()
    df.to_csv('outputs/benchmark_results.csv', index=False)
    print("\nResults saved to outputs/benchmark_results.csv")

    # Generate comparison plot for record 103 with MA noise (paper example)
    plot_denoising_comparison('103', 'ma')
