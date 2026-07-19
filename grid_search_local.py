from code_ecg import (
    download_physionet_record, load_ecg_signal, preprocess_signal,
    load_noise_signal, add_noise, segment_heartbeats,
    denoise_kpca, reconstruct_signal, calculate_mse
)

def grid_search_kpca(record_list, noise_list, snr_db=5,
                     kernels=None,
                     n_components_list=None,
                     gammas=None,
                     degrees=None):
    """Grid search for optimal KPCA hyperparameters."""
    kernels = kernels or ['rbf', 'poly']
    n_components_list = n_components_list or [4, 6, 8]
    gammas = gammas or [0.001, 0.01, 0.1]
    degrees = degrees or [2, 3, 4]
    best_results = {}

    for record_name in record_list:
        record_path = download_physionet_record('mitdb', record_name)
        signal_data, fs = load_ecg_signal(record_path)
        clean_signal = preprocess_signal(signal_data, fs)
        clean_beats = segment_heartbeats(clean_signal, fs)
        clean_flat = reconstruct_signal(clean_beats)

        best_results[record_name] = {}

        for noise_type in noise_list:
            noise_data = load_noise_signal(noise_type)[:len(clean_signal)]
            noisy_signal = add_noise(clean_signal, noise_data, snr_db)
            noisy_beats = segment_heartbeats(noisy_signal, fs)

            best_mse = float('inf')
            best_params = {}

            for kernel in kernels:
                for n_comp in n_components_list:
                    if kernel == 'rbf':
                        for gamma in gammas:
                            denoised = reconstruct_signal(
                                denoise_kpca(noisy_beats, kernel=kernel,
                                           n_components=n_comp, gamma=gamma))
                            mse = calculate_mse(clean_flat[:len(denoised)], denoised)
                            if mse < best_mse:
                                best_mse = mse
                                best_params = {'kernel': kernel, 'n_components': n_comp, 'gamma': gamma}

                    elif kernel == 'poly':
                        for degree in degrees:
                            denoised = reconstruct_signal(
                                denoise_kpca(noisy_beats, kernel=kernel,
                                           n_components=n_comp, degree=degree))
                            mse = calculate_mse(clean_flat[:len(denoised)], denoised)
                            if mse < best_mse:
                                best_mse = mse
                                best_params = {'kernel': kernel, 'n_components': n_comp, 'degree': degree}

            best_results[record_name][noise_type] = {
                'best_mse': best_mse,
                'best_params': best_params
            }
            print(f"{record_name}\t{noise_type}\tMSE={best_mse:.2f}\t{best_params}")

    return best_results


# Precomputed optimal parameters (paper defaults: RBF, n_components=6, gamma=0.01)
best_params = {
    '100': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
    '102': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
    '103': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
    '105': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
    '111': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
    '116': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
    '122': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
    '205': {'ma': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'em': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01},
            'wn': {'kernel': 'rbf', 'n_components': 6, 'gamma': 0.01}},
}


if __name__ == "__main__":
    # Held-out evaluation records are intentionally absent.
    records = ['100', '102', '103', '105']
    noises = ['ma', 'em', 'wn']

    print("Running grid search...")
    print("Record\tNoise\tMSE\tParams")
    print("-" * 60)
    results = grid_search_kpca(records, noises)
