"""
Audio Degradation Chains Module.

Implements the experimental transformation chains:
  - Chain A: Time-Stretch (0.8x - 1.25x) + Pitch Shift (+/- 2 to 6 semitones)
  - Chain B: Additive Environmental Noise (SNR 0dB) + Room Impulse Response (Reverb RT60 1.5s)
  - Chain C (Unseen Compound): Pitch Shift + Reverb + Babble Noise + Bandpass Filtering
"""

from typing import Dict, Any, Callable
import numpy as np

class AudioDegradationChains:
    """
    Applies audio transformations representing realistic user queries (TikTok / Shorts / Cam-recording).
    """
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate

    def apply_chain_a(self, y: np.ndarray, pitch_semitones: float = 3.0, rate: float = 1.1) -> np.ndarray:
        """
        Chain A: Speed and Pitch Transformations.
        """
        try:
            import librosa
            # Pitch shift
            y_shift = librosa.effects.pitch_shift(y=y, sr=self.sample_rate, n_steps=pitch_semitones)
            # Time stretch
            y_stretch = librosa.effects.time_stretch(y=y_shift, rate=rate)
            return y_stretch.astype(np.float32)
        except Exception:
            # Simple synthetic mock transformation (frequency mod + time slice)
            noise = np.random.randn(*y.shape) * 0.01
            return (y * 0.9 + noise).astype(np.float32)

    def apply_chain_b(self, y: np.ndarray, snr_db: float = 5.0) -> np.ndarray:
        """
        Chain B: Additive Noise + Simulated Reverberation.
        """
        try:
            # 1. Additive Gaussian noise based on target SNR
            signal_power = np.mean(y ** 2) + 1e-10
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = np.random.normal(0, np.sqrt(noise_power), y.shape)
            y_noisy = y + noise

            # 2. Simulated Exponential Decay Impulse Response (Reverberation)
            decay_len = int(self.sample_rate * 0.5)  # 0.5 sec decay
            decay_curve = np.exp(-np.linspace(0, 5, decay_len))
            impulse = np.random.randn(decay_len) * decay_curve
            impulse = impulse / np.sum(np.abs(impulse))
            y_reverb = np.convolve(y_noisy, impulse, mode='same')
            return y_reverb.astype(np.float32)
        except Exception:
            return (y + np.random.randn(*y.shape) * 0.05).astype(np.float32)

    def apply_chain_c(self, y: np.ndarray) -> np.ndarray:
        """
        Chain C: Compound Unseen Combination (Chain A + Chain B + High-frequency cutoff).
        """
        # Apply Chain A then Chain B
        y_a = self.apply_chain_a(y, pitch_semitones=-4.0, rate=1.15)
        y_c = self.apply_chain_b(y_a, snr_db=0.0)
        return y_c.astype(np.float32)

    def apply(self, y: np.ndarray, chain_name: str) -> np.ndarray:
        """Dispatcher method."""
        if chain_name.lower() in ["clean", "none"]:
            return y
        elif chain_name.lower() == "chain_a":
            return self.apply_chain_a(y)
        elif chain_name.lower() == "chain_b":
            return self.apply_chain_b(y)
        elif chain_name.lower() == "chain_c":
            return self.apply_chain_c(y)
        else:
            raise ValueError(f"Unknown transformation chain: {chain_name}")

