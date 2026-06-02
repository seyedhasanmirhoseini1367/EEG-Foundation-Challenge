"""EEG signal preprocessing utilities: bandpass, lowpass, highpass, and notch filters."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


def butter_bandpass(lowcut: float, highcut: float, fs: float, order: int = 4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    return butter(order, [low, high], btype='band')


def butter_bandpass_filter(data: np.ndarray, lowcut: float, highcut: float,
                           fs: float, order: int = 4) -> np.ndarray:
    """Zero-phase bandpass filter (no phase distortion)."""
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data)


def butter_lowpass(cutoff: float, fs: float, order: int = 4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    return butter(order, normal_cutoff, btype='low')


def butter_lowpass_filter(data: np.ndarray, cutoff: float, fs: float,
                          order: int = 4) -> np.ndarray:
    b, a = butter_lowpass(cutoff, fs, order=order)
    return filtfilt(b, a, data)


def butter_highpass(cutoff: float, fs: float, order: int = 4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    return butter(order, normal_cutoff, btype='high')


def butter_highpass_filter(data: np.ndarray, cutoff: float, fs: float,
                           order: int = 4) -> np.ndarray:
    b, a = butter_highpass(cutoff, fs, order=order)
    return filtfilt(b, a, data)


def notch_filter(data: np.ndarray, freq: float, fs: float,
                 quality_factor: int = 30) -> np.ndarray:
    """Remove powerline noise (50 or 60 Hz)."""
    w0 = freq / (fs / 2)
    b, a = iirnotch(w0, quality_factor)
    return filtfilt(b, a, data)


def preprocess_eeg(data: np.ndarray, fs: float,
                   bandpass: tuple = (1.0, 70.0),
                   notch_freq: float = 50.0) -> np.ndarray:
    """
    Standard EEG preprocessing pipeline applied per-channel.

    Args:
        data: EEG array of shape (n_channels, n_times)
        fs: Sampling frequency in Hz
        bandpass: (low_hz, high_hz) passband; set to None to skip
        notch_freq: Powerline frequency to remove; set to None to skip

    Returns:
        Filtered EEG array, same shape as input
    """
    out = data.copy()
    for ch in range(out.shape[0]):
        if bandpass is not None:
            out[ch] = butter_bandpass_filter(out[ch], bandpass[0], bandpass[1], fs)
        if notch_freq is not None:
            out[ch] = notch_filter(out[ch], notch_freq, fs)
    return out
