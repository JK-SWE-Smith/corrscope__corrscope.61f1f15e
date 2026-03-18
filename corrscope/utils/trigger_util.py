from typing import Union, Optional, TYPE_CHECKING

import numpy as np

import corrscope.utils.scipy.signal as signal
from corrscope.util import iround
from corrscope.wave_common import f32

if TYPE_CHECKING:
    import corrscope.triggers as t

# 0 = no amplification (estimated period too short).
# 1 = full area compensation (estimated period too long).
EDGE_COMPENSATION = 0.9
MAX_AMPLIFICATION = 2

# Return value of get_period.
UNKNOWN_PERIOD = 0


# get_trigger()
def get_period(data: np.ndarray, subsmp_per_s: float, max_freq: float, self:
    'Optional[t.CorrelationTrigger]'=None) -> int:
    """
    Use tweaked autocorrelation to estimate the period (AKA pitch) of a signal.
    Loosely inspired by https://github.com/endolith/waveform_analysis

    Design principles:
    - It is better to overestimate the period than underestimate.
        - Underestimation leads to bad triggering.
        - Overestimation only leads to slightly increased x-distance.
    - When the wave is exiting the field of view,
        do NOT estimate an egregiously large period.
    - Do not report a tiny period when faced with YM2612 FM feedback/noise.
        - See get_min_period() docstring.

    Return value:
    - Returns UNKNOWN_PERIOD (0) if period cannot be estimated.
        This is a good placeholder value since it causes buffers/etc. to be basically
        not updated.
    """
    # Handle empty or very short data
    n = len(data)
    if n < 2:
        return UNKNOWN_PERIOD
    
    # Calculate minimum period from max_freq
    # This prevents detecting periods shorter than what max_freq allows
    min_period = int(np.ceil(subsmp_per_s / max_freq)) if max_freq > 0 else 1
    
    # Need at least 2 periods of data to do meaningful autocorrelation
    if n < min_period * 2:
        return UNKNOWN_PERIOD
    
    # Remove DC offset (mean) to focus on periodic components
    data = data - np.mean(data)
    
    # Compute normalized autocorrelation
    # Using numpy correlate with 'full' mode
    autocorr = np.correlate(data, data, mode='full')
    # Take positive lags only (second half of the full correlation)
    autocorr = autocorr[n-1:]
    
    # Normalize by the zero-lag value
    if autocorr[0] != 0:
        autocorr = autocorr / autocorr[0]
    
    # Define search range for the first peak
    # Start from min_period to avoid detecting noise/ripples at the beginning
    # End at n//2 to avoid detecting very long periods (half the buffer)
    search_start = min_period
    search_end = n // 2
    
    if search_start >= search_end:
        return UNKNOWN_PERIOD
    
    search_region = autocorr[search_start:search_end]
    
    # Use scipy's find_peaks to locate peaks in the autocorrelation
    # Height threshold of 0.1 filters out minor fluctuations
    peaks, _ = signal.find_peaks(search_region, height=0.1)
    
    if len(peaks) == 0:
        return UNKNOWN_PERIOD
    
    # Select the first significant peak (fundamental period)
    first_peak_idx = peaks[0]
    period = search_start + first_peak_idx
    
    # Edge compensation: if the estimated period is too large relative to the data,
    # the wave might be exiting the field of view. Limit the period.
    max_allowed_period = int(n * EDGE_COMPENSATION)
    if period > max_allowed_period:
        period = max_allowed_period
    
    return int(period)


# update_buffer()
MIN_AMPLITUDE = 0.01


def normalize_buffer(data: np.ndarray) -> None:
    """
    Rescales `data` in-place.
    """
    peak = np.amax(abs(data))
    data /= max(peak, MIN_AMPLITUDE)


Arithmetic = Union[np.ndarray, float]


def lerp(x: Arithmetic, y: Arithmetic, a: float) -> Arithmetic:
    return x * (1 - a) + y * a


def abs_max(data, offset=0):
    return np.amax(np.abs(data)) + offset
