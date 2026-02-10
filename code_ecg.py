import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.decomposition import PCA, KernelPCA
import wfdb
import pywt
import os
import urllib.request
from sklearn.metrics import mean_squared_error
import math

# Set random seed for reproducibility
np.random.seed(42)

# Directory to store downloaded data
data_dir = 'ecg_data'
os.makedirs(data_dir, exist_ok=True)

def download_physionet_record(db_name, record_name):
    """Download record from PhysioNet database if it doesn't exist."""
    local_path = os.path.join(data_dir, record_name)
    if not os.path.exists(local_path + '.dat'):
        print(f"Downloading {record_name} from {db_name}...")
        wfdb.dl_database(db_name, data_dir, [record_name])
    return local_path

def load_ecg_signal(record_path, channel=0):
    """Load ECG signal from the specified record."""
    record = wfdb.rdrecord(record_path, channels=[channel])
    # 10 seconds at 360Hz = 3600 samples (paper specification)
    samples = min(3600, len(record.p_signal))
    signal_data = record.p_signal[:samples, 0]
    fs = record.fs
    return signal_data, fs

def load_noise_signal(noise_type):
    """Load noise from NSTDB database."""
    if noise_type in ['ma', 'em']:
        noise_record = download_physionet_record('nstdb', 'em' if noise_type == 'em' else 'ma')
        noise_data, _ = load_ecg_signal(noise_record)
    else:  # white noise
        noise_data = np.random.normal(0, 1, 3600)
    return noise_data

def preprocess_signal(signal_data, fs):
    """Preprocess ECG signal to remove PLI and BW."""
    # Apply wavelet transform to remove 60Hz PLI and baseline wander
    coeffs = pywt.wavedec(signal_data, 'sym8', level=6)
    
    # Remove baseline wander (very low frequency)
    coeffs[0] = np.zeros_like(coeffs[0])
    
    # Remove power line interference (around 60Hz)
    # For 360Hz sampling rate, 60Hz ~ Level 3
    coeffs[3] = pywt.threshold(coeffs[3], np.std(coeffs[3])*0.5, 'hard')
    
    # Reconstruct signal
    clean_signal = pywt.waverec(coeffs, 'sym8')
    
    # Trim to original length
    clean_signal = clean_signal[:len(signal_data)]
    
    return clean_signal

def add_noise(signal, noise, snr_db):
    """Add noise to signal with specified SNR in dB."""
    # Calculate signal power
    signal_power = np.mean(signal**2)
    
    # Calculate noise power
    noise_power = np.mean(noise**2)
    
    # Calculate scaling factor for noise
    k = np.sqrt(signal_power / (noise_power * 10**(snr_db/10)))
    
    # Scale noise and add to signal
    scaled_noise = noise / k
    
    return signal + scaled_noise

def segment_heartbeats(signal, fs, beat_length=311):
    """Segment ECG signal into heartbeats."""
 
    num_beats = len(signal) // beat_length
    beats = np.zeros((num_beats, beat_length))
    
    for i in range(num_beats):
        start = i * beat_length
        end = start + beat_length
        if end <= len(signal):
            beats[i, :] = signal[start:end]
            
    return beats


def denoise_pca(beats, n_components=5):
    """Denoise ECG beats using PCA."""
    # Center the data
    mean_beat = np.mean(beats, axis=0)
    normalized_beats = (beats - mean_beat)
    
    # Apply PCA
    pca = PCA(n_components=n_components)
    principal_components = pca.fit_transform(normalized_beats)
    
    # Reconstruct beats
    reconstructed_beats = pca.inverse_transform(principal_components) + mean_beat
    
    return reconstructed_beats


def denoise_dwt(signal_data, wavelet='sym8', level=None):
    """Denoise signal using DWT."""
    max_level = pywt.dwt_max_level(len(signal_data), pywt.Wavelet(wavelet).dec_len)
    level = min(8, max_level) if level is None else min(level, max_level)
    coeffs = pywt.wavedec(signal_data, wavelet, level=level)
    # sqtwolog threshold as in paper
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(signal_data)))
    denoised_coeffs = [coeffs[0]]
    for c in coeffs[1:]:
        denoised_coeffs.append(pywt.threshold(c, threshold, mode='hard'))
    return pywt.waverec(denoised_coeffs, wavelet)[:len(signal_data)]


def denoise_kpca(beats, kernel='rbf', n_components=6, gamma=0.01, degree=3):
    """Denoise ECG beats using Kernel PCA."""
    X = np.array(beats)
    mean_beat = np.mean(X, axis=0)
    X = X - mean_beat

    kpca_args = {
        'n_components': n_components,
        'kernel': kernel,
        'fit_inverse_transform': True
    }

    if kernel == 'rbf':
        kpca_args['gamma'] = gamma
    if kernel == 'poly':
        kpca_args['degree'] = degree

    kpca = KernelPCA(**kpca_args)
    X_kpca = kpca.fit_transform(X)
    X_reconstructed = kpca.inverse_transform(X_kpca) + mean_beat

    return X_reconstructed

def reconstruct_signal(beats):
    """Reconstruct full signal from beats."""
    # Flatten the matrix of beats into a single signal
    reconstructed = beats.flatten()
    return reconstructed

def calculate_mse(original, denoised):
    """Calculate Mean Squared Error (paper metric)."""
    return mean_squared_error(original, denoised)


def calculate_rmse(original, denoised):
    """Calculate Root Mean Squared Error."""
    return math.sqrt(mean_squared_error(original, denoised))

def plot_results(original, noisy, pca_denoised, kpca_denoised, title):
    """Plot original, noisy and denoised signals."""
    plt.figure(figsize=(15, 10))
    
    plt.subplot(4, 1, 1)
    plt.plot(original)
    plt.title('Original ECG Signal')
    plt.grid(True)
    
    plt.subplot(4, 1, 2)
    plt.plot(noisy)
    plt.title(f'Noisy ECG Signal ({title})')
    plt.grid(True)
    
    plt.subplot(4, 1, 3)
    plt.plot(pca_denoised)
    plt.title('PCA Denoised Signal')
    plt.grid(True)
    
    plt.subplot(4, 1, 4)
    plt.plot(kpca_denoised)
    plt.title('KPCA Denoised Signal')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()


