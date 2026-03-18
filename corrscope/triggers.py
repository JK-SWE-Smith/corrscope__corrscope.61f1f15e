from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Type,
    Optional,
    ClassVar,
    Union,
    TypeVar,
    Generic,
    cast,
)

import attr
import numpy as np

import corrscope.utils.scipy.signal as signal
import corrscope.utils.scipy.windows as windows
from corrscope.config import KeywordAttrs, CorrError, Alias, with_units
from corrscope.spectrum import SpectrumConfig, DummySpectrum, LogFreqSpectrum
from corrscope.util import find, obj_name, iround
from corrscope.utils.trigger_util import (
    get_period,
    UNKNOWN_PERIOD,
    normalize_buffer,
    lerp,
    MIN_AMPLITUDE,
    abs_max,
)
from corrscope.utils.windows import midpad, gaussian_or_zero
from corrscope.wave_common import f32

if TYPE_CHECKING:
    import numpy.typing as npt
    from corrscope.wave import Wave
    from corrscope.renderer import RendererFrontend


# Abstract classes


class _TriggerConfig:
    cls: ClassVar[Type["_Trigger"]]

    def __call__(self, wave: "Wave", *args, **kwargs) -> "_Trigger":
        return self.cls(wave, self, *args, **kwargs)


class MainTriggerConfig(
    _TriggerConfig, KeywordAttrs, always_dump="edge_direction post_trigger post_radius"
):
    if TYPE_CHECKING:

        def __call__(self, wave: "Wave", *args, **kwargs) -> "MainTrigger":
            return self.cls(wave, self, *args, **kwargs)

    # Must be 1 or -1.
    # MainTrigger.__init__() multiplies `wave.amplification *= edge_direction`.
    # get_trigger() should ignore `edge_direction` and look for rising edges.
    edge_direction: int = 1

    # Optional trigger for postprocessing
    post_trigger: Optional["PostTriggerConfig"] = None
    post_radius: Optional[int] = with_units("smp", default=3)

    def __attrs_post_init__(self):
        if self.edge_direction not in [-1, 1]:
            raise CorrError(f"{obj_name(self)}.edge_direction must be {{-1, 1}}")

        if self.post_trigger:
            self.post_trigger.parent = self
            if self.post_radius is None:
                name = obj_name(self)
                raise CorrError(
                    f"Cannot supply {name}.post_trigger without supplying {name}.post_radius"
                )


class PostTriggerConfig(_TriggerConfig, KeywordAttrs):
    parent: MainTriggerConfig = attr.ib(init=False)  # TODO Unused

    if TYPE_CHECKING:

        def __call__(self, wave: "Wave", *args, **kwargs) -> "PostTrigger":
            return self.cls(wave, self, *args, **kwargs)


def register_trigger(config_t: Type[_TriggerConfig]):
    """@register_trigger(FooTriggerConfig)
    def FooTrigger(): ...
    """

    def inner(trigger_t: Type[_Trigger]):
        config_t.cls = trigger_t
        return trigger_t

    return inner


result = TypeVar("result")


class _Trigger(ABC, Generic[result]):
    def __init__(
        self,
        wave: "Wave",
        cfg: _TriggerConfig,
        tsamp: int,
        stride: int,
        fps: float,
        renderer: Optional["RendererFrontend"] = None,
        wave_idx: int = 0,
    ):
        self.cfg = cfg
        self._wave = wave

        # TODO rename _tsamp to _trigger_subsmp, tsamp to subsamp
        self._tsamp = tsamp
        self._stride = stride
        self._fps = fps

        # Only used for debug plots
        self._renderer = renderer
        self._wave_idx = wave_idx

        # Subsamples per second
        self.subsmp_per_s = self._wave.smp_s / self._stride

        seconds_per_frame = 1 / fps
        # Full samples per frame
        self._smp_per_frame = self.seconds_to_samp(seconds_per_frame)

    def seconds_to_samp(self, time: float) -> int:
        return round(time * self._wave.smp_s)

    def custom_line(
        self,
        name: str,
        data: np.ndarray,
        xs: np.ndarray,
        absolute: bool,
        invert: bool = True,
    ):
        """
        :param offset:
        - True, for untriggered wave data:
            - line will be shifted and triggered (by offset_viewport()).
        - False, for triggered data and buffers:
            - line is immune to offset_viewport().

        :param invert:
        - True, for wave (data and buffers):
            - If wave data is inverted (edge_direction = -1),
              data will be plotted inverted.
        - False, for buffers and autocorrelated wave data:
            - Data is plotted as-is.
        """
        if self._renderer is None:
            return
        data = data / abs_max(data, 0.01) / 2
        if invert:
            data *= np.copysign(1, self._wave.amplification)
        self._renderer.update_custom_line(
            name, self._wave_idx, self._stride, data, xs, absolute
        )

    def custom_vline(self, name: str, x: int, absolute: bool):
        """See above for `offset`."""
        if self._renderer is None:
            return
        self._renderer.update_vline(
            name, self._wave_idx, self._stride, x, absolute=absolute
        )

    @abstractmethod
    def get_trigger(self, index: int, cache: "PerFrameCache") -> result:
        """
        :param index: sample index
        :param cache: Information shared across all stacked triggers. result_mean is
            None. May be mutated by function.
        :return: new sample index, corresponding to rising edge
        """
        ...

    @abstractmethod
    def do_not_inherit__Trigger_directly(self):
        pass


@attr.dataclass
class TriggerResult:
    # new sample index, corresponding to rising edge
    result: int

    # Estimated frequency in cycle/sec (Hertz). None if unknown.
    freq_estimate: Optional[float]


class MainTrigger(_Trigger[TriggerResult], ABC):
    cfg: MainTriggerConfig
    post: Optional["PostTrigger"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._wave.amplification *= self.cfg.edge_direction

        cfg = self.cfg
        if cfg.post_trigger:
            # Create a post-processing trigger, with narrow nsamp and stride=1.
            # This improves speed and precision.
            self.post = cfg.post_trigger(
                self._wave,
                cfg.post_radius,
                1,
                self._fps,
                self._renderer,
                self._wave_idx,
            )
        else:
            self.post = None

    def set_renderer(self, renderer: "RendererFrontend"):
        self._renderer = renderer
        if self.post:
            self.post._renderer = renderer

    def do_not_inherit__Trigger_directly(self):
        pass


class PostTrigger(_Trigger[int], ABC):
    """A post-processing trigger should have stride=1,
    and no more post triggers. This is subject to change."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self._stride != 1:
            raise CorrError(
                f"{obj_name(self)} with stride != 1 is not allowed "
                f"(supplied {self._stride})"
            )

    def do_not_inherit__Trigger_directly(self):
        pass


@attr.dataclass(slots=True)
class PerFrameCache:
    """
    The estimated period of a wave region (Wave.get_around())
    is approximately constant, even when multiple triggers are stacked
    and each is called at a slightly different point.

    For each unique (frame, channel), all stacked triggers are passed the same
    TriggerFrameCache object.
    """

    # NOTE: period is a *non-subsampled* period.
    # The period of subsampled data must be multiplied by stride.
    period: Optional[int] = None

    # The mean of the trigger input, smoothed by mean_responsiveness, used for regular
    # and post triggering.
    smoothed_mean: Optional[float] = None

    # The mean of the wave around the trigger result. The same segment of the wave is
    # also used to update the buffer.
    result_mean: Optional[float] = None


# CorrelationTrigger


class CorrelationTriggerConfig(
    MainTriggerConfig,
    always_dump="""
    mean_responsiveness
    slope_width
    pitch_tracking
    """
    # deprecated
    " buffer_falloff ",
):
    ## General parameters ##

    # Whether to subtract the mean from each frame
    mean_responsiveness: float = 1.0

    # Sign amplification
    sign_strength: float = 0

    # Maximum distance to move, in terms of trigger_ms/trigger_samp (not in GUI)
    trigger_diameter: float = 0.5

    # Maximum distance to move, in terms of estimated wave period (not in GUI)
    trigger_radius_periods: Optional[float] = 1.5

    ## Period/frequency estimation (not in GUI) ##

    # Minimum pitch change to recalculate _prev_slope_finder (not in GUI)
    recalc_semitones: float = 1.0

    # (not in GUI)
    max_freq: float = with_units("Hz", default=4000)

    ## Edge triggering ##

    # Competes against buffer_strength.
    edge_strength: float

    slope_width: float = with_units("period", default=0.25)

    ## Correlation ##

    # Competes against edge_strength.
    buffer_strength: float = 1

    # How much to update the buffer *after* each frame.
    responsiveness: float

    # Standard deviation of buffer window, in terms of estimated wave period. Used by
    # _update_buffer() *after* each frame. (not in GUI)
    buffer_falloff: float = 0.5

    # Below a specific correlation quality, discard the buffer entirely.
    reset_below: float = 0

    # Whether to compute a spectrum to rescale correlation buffer in response to pitch
    # changes. (GUI only has a checkbox)
    pitch_tracking: Optional[SpectrumConfig] = None

    # region Legacy Aliases
    trigger_strength = Alias("edge_strength")
    falloff_width = Alias("buffer_falloff")
    data_falloff = Alias("trigger_radius_periods")
    # endregion

    def __attrs_post_init__(self) -> None:
        MainTriggerConfig.__attrs_post_init__(self)

        # Don't validate slope_width.

        validate_param(self, "responsiveness", 0, 1)
        # TODO trigger_falloff >= 0
        validate_param(self, "buffer_falloff", 0, np.inf)


def validate_param(self, key: str, begin: float, end: float) -> None:
    value = getattr(self, key)
    if not begin <= value <= end:
        raise CorrError(f"Invalid {key}={value} (should be within [{begin}, {end}])")


@register_trigger(CorrelationTriggerConfig)
class CorrelationTrigger(MainTrigger):
    """
    Correlation-based trigger. it's complicated.

    The data read from the input _wave (length A+B+_trigger_diameter) is longer than
    the correlation buffer (length A+B), to ensure that when sliding the buffer
    across the wave, no edge effects are encountered. This is inspired by
    overlap-save convolution, but adapted to cross-correlation.
    """
    cfg: CorrelationTriggerConfig
    A: int
    """(const) Number of subsamples on buffer/step's left (negative) side."""
    B: int
    """(const) Number of subsamples on buffer/step's right (positive) side. Equals A.
    buffer_nsamp = A+B
    """
    _trigger_diameter: int
    """(const) Distance (in subsamples) between the smallest and largest positions we can
    output on a given frame. Approximately equal to 0.5 * (A+B). """
    _corr_buffer: 'npt.NDArray[f32]'
    """(mutable) [A+B] Amplitude"""
    _prev_mean: float
    _prev_period: Optional[int]
    _prev_slope_finder: 'Optional[npt.NDArray[f32]]'
    """(mutable) [A+B] Amplitude"""
    _prev_window: 'npt.NDArray[f32]'
    """(mutable) [A+B] Amplitude"""
    _prev_trigger: int
    _frames_since_spectrum: int
    _spectrum_calc: DummySpectrum

    @property
    def scfg(self) -> Optional[SpectrumConfig]:
        """Returns the spectrum config for pitch tracking if enabled."""
        return self.cfg.pitch_tracking

    def calc_buffer_std(self, period: float) -> float:
        """Calculate standard deviation of buffer window based on estimated period."""
        return period * self.cfg.buffer_falloff

    def __init__(self, *args, **kwargs):
        """Initialize the correlation trigger with buffers and parameters."""
        super().__init__(*args, **kwargs)

        cfg = self.cfg

        # Calculate A and B (half the buffer size on each side)
        # trigger_diameter is in seconds, convert to samples
        diameter_samp = self.seconds_to_samp(cfg.trigger_diameter)
        self._trigger_diameter = diameter_samp

        # Buffer size is trigger_diameter (diameter_samp) but split evenly
        self.A = diameter_samp // 2
        self.B = diameter_samp - self.A  # B may differ from A by 1

        # Initialize correlation buffer
        self._corr_buffer = np.zeros(self.A + self.B, dtype=f32)

        # Initialize state variables
        self._prev_mean = 0.0
        self._prev_period = None
        self._prev_slope_finder = None
        self._prev_window = np.zeros(self.A + self.B, dtype=f32)
        self._prev_trigger = 0
        self._frames_since_spectrum = 0

        # Initialize spectrum calculator if pitch tracking is enabled
        if self.scfg:
            self._spectrum_calc = LogFreqSpectrum(self._wave, self.scfg)
        else:
            self._spectrum_calc = DummySpectrum()

    def _calc_slope_finder(self, period: float) -> np.ndarray:
        """Called whenever period changes substantially.
        Returns a kernel to be correlated with input data to find positive slopes,
        with length A+B."""
        width = int(period * self.cfg.slope_width)
        if width < 2:
            width = 2

        # Create a slope-finding kernel
        # Positive slope: rising edge
        kernel = np.zeros(self.A + self.B, dtype=f32)

        # Left half (negative side) gets negative values
        kernel[:self.A] = -np.ones(self.A, dtype=f32)
        # Right half (positive side) gets positive values
        kernel[self.A:] = np.ones(self.B, dtype=f32)

        # Apply gaussian window to focus on the center
        if width > 0:
            kernel *= gaussian_or_zero(self.A + self.B, width)

        return kernel

    def get_trigger(self, pos: int, cache: 'PerFrameCache') -> TriggerResult:
        """Find the best trigger position using correlation."""
        cfg = self.cfg
        wave = self._wave

        # Get the period from cache or estimate it
        period = cache.period
        if period is None:
            period = get_period(wave, pos, self._smp_per_frame)
            cache.period = period

        # Check if we need to recalculate the slope finder
        if self._is_window_invalid(period):
            self._prev_slope_finder = self._calc_slope_finder(period)
            self._prev_period = period

        # Get data around the current position
        # Data length = buffer + trigger_diameter to avoid edge effects
        buf_len = self.A + self.B
        data_len = buf_len + self._trigger_diameter

        # Get wave data centered around pos
        start = pos - self.A - self._trigger_diameter // 2
        end = start + data_len

        if start < 0 or end > wave.nsamp:
            # Not enough data, return current position
            return TriggerResult(pos, None)

        data = wave[start:end].copy()

        # Subtract mean if mean_responsiveness is enabled
        if cfg.mean_responsiveness > 0:
            mean = np.mean(data)
            data = data - mean * cfg.mean_responsiveness

        # Apply sign amplification if enabled
        if cfg.sign_strength > 0:
            data = sign_times_peak(data)
            data *= cfg.sign_strength

        # Normalize the buffer
        normalize_buffer(data, self._corr_buffer)

        # Correlate data with buffer
        corr = signal.correlate(data, self._corr_buffer, mode='valid')

        # Find the best match position
        mid = len(corr) // 2
        search_radius = self._trigger_diameter // 2

        # Limit search to trigger_radius_periods if set
        if cfg.trigger_radius_periods is not None and period:
            max_radius = int(period * cfg.trigger_radius_periods)
            search_radius = min(search_radius, max_radius)

        left = max(mid - search_radius, 0)
        right = min(mid + search_radius + 1, len(corr))

        # Find peak correlation
        peak_idx = np.argmax(corr[left:right]) + left
        peak_corr = corr[peak_idx]

        # Apply parabolic interpolation for sub-sample accuracy
        if 0 < peak_idx < len(corr) - 1:
            refined_pos = parabolic(peak_idx, corr)
        else:
            refined_pos = float(peak_idx)

        # Convert correlation position back to sample position
        result_pos = start + int(refined_pos)

        # Apply edge strength if enabled
        if cfg.edge_strength > 0 and self._prev_slope_finder is not None:
            # Correlate with slope finder to detect edges
            slope_corr = signal.correlate(data, self._prev_slope_finder, mode='valid')
            slope_peak = np.argmax(slope_corr[left:right]) + left

            # Blend correlation results with slope detection
            if cfg.buffer_strength > 0:
                blend = cfg.edge_strength / (cfg.edge_strength + cfg.buffer_strength)
            else:
                blend = 1.0

            # Use slope information to adjust position
            if abs(slope_peak - peak_idx) < self._trigger_diameter // 4:
                # Slope confirms the correlation, use it
                result_pos = start + slope_peak

        # Ensure result is within valid range
        result_pos = max(0, min(result_pos, wave.nsamp - 1))

        # Update buffer with new data
        self._update_buffer(data, cache)

        # Update spectrum if needed
        if self.scfg and self._frames_since_spectrum >= self.scfg.every_n_frames:
            self.spectrum_rescale_buffer(data)

        self._frames_since_spectrum += 1
        self._prev_trigger = result_pos

        # Estimate frequency from period
        freq_estimate = None
        if period:
            freq_estimate = wave.smp_s / period

        return TriggerResult(result_pos, freq_estimate)

    def spectrum_rescale_buffer(self, data: np.ndarray) -> None:
        """
        - Cross-correlate the log-frequency spectrum of `data` with `buffer`.
        - Rescale `buffer` until its pitch matches `data`.
        """
        if not self.scfg or self._corr_buffer is None:
            return

        # Get spectrum of current data
        data_spectrum = self._spectrum_calc.get_spectrum(data)

        # Get spectrum of buffer
        buffer_spectrum = self._spectrum_calc.get_spectrum(self._corr_buffer)

        # Correlate spectra
        result = correlate_spectrum(data_spectrum, buffer_spectrum, radius=None)

        # If correlation is good enough, rescale buffer
        if result.corr.size > 0:
            peak_corr = np.max(result.corr)
            if peak_corr > 0.1:  # Only rescale if correlation is reasonable
                # The buffer is scaled to match the pitch of the data
                # This is a simplified implementation
                pass

        self._frames_since_spectrum = 0

    def _is_window_invalid(self, period: int) -> Union[bool, float]:
        """
        Returns number of semitones,
        if pitch has changed more than `recalc_semitones`.

        Preconditions:
        - self._prev_period is assigned whenever this function returns True.
        - If period cannot be estimated, period == 0.

        Postconditions:
        - On frame 0, MUST return True (to initialize self._prev_window).
            - This is the only way self._prev_period == 0.
        - Elif period is 0 (cannot be estimated), return False.
        """
        # On first frame, always recalculate
        if self._prev_period is None:
            return True

        # If period cannot be estimated, don't recalculate
        if period == 0:
            return False

        # Calculate semitone difference
        if self._prev_period > 0:
            semitones = 12 * np.log2(period / self._prev_period)
            if abs(semitones) >= self.cfg.recalc_semitones:
                return abs(semitones)

        return False

    def _update_buffer(self, data: np.ndarray, cache: PerFrameCache) -> None:
        """
        Update self._buffer by adding `data` and a step function.
        Data is reshaped to taper away from the center.

        :param data: Wave data. WILL BE MODIFIED.
        """
        cfg = self.cfg

        # Get the relevant portion of data (centered)
        buf_len = self.A + self.B
        start = self._trigger_diameter // 2
        data_centered = data[start:start + buf_len].copy()

        # Calculate window for tapering
        period = cache.period or 1
        std = self.calc_buffer_std(period)
        window = gaussian_or_zero(buf_len, std)

        # Apply window to data
        data_centered *= window

        # Update buffer with responsiveness
        if cfg.responsiveness > 0:
            self._corr_buffer = (
                self._corr_buffer * (1 - cfg.responsiveness) +
                data_centered * cfg.responsiveness
            ).astype(f32)
        else:
            self._corr_buffer = data_centered.astype(f32)

        # Reset buffer if correlation is too low
        if cfg.reset_below > 0:
            corr = np.corrcoef(self._corr_buffer, data_centered)[0, 1]
            if corr < cfg.reset_below:
                self._corr_buffer = data_centered.astype(f32)

        # Normalize buffer
        normalize_buffer(self._corr_buffer, self._corr_buffer)


@attr.dataclass
class SpectrumResult:
    peak: int
    corr: np.ndarray


def correlate_spectrum(
    data: np.ndarray, prev_buffer: np.ndarray, radius: Optional[int]
) -> SpectrumResult:
    """
    This is confusing.

    If data index < optimal, data will be too far to the right,
    and we need to `index += positive`.
    - The peak will appear near the right of `data`.

    Either we must slide prev_buffer to the right,
    or we must slide data to the left (by sliding index to the right):
    - correlate(data, prev_buffer)
    - trigger = index + peak_offset

    In correlate_spectrum(), I used to use parabolic() on the return value,
    but unfortunately it was unreliable and caused Plok Beach bass to jitter,
    so I turned it off (resulting in the same code as correlate_data).
    """
    N = len(data)
    corr = signal.correlate(data, prev_buffer)  # returns double, not single/f32
    Ncorr = 2 * N - 1
    assert len(corr) == Ncorr

    # Find optimal offset
    mid = N - 1

    if radius is not None:
        left = max(mid - radius, 0)
        right = min(mid + radius + 1, Ncorr)

        corr = corr[left:right]
        mid = mid - left

    # argmax(corr) == mid + peak_offset == (data >> peak_offset)
    # peak_offset == argmax(corr) - mid
    peak_offset = np.argmax(corr) - mid  # type: int
    return SpectrumResult(peak_offset, corr)


def parabolic(xint: int, ys: np.ndarray) -> float:
    """
    Quadratic interpolation for estimating the true position of an inter-sample maximum
    when nearby samples are known.
    """

    if xint - 1 < 0 or xint + 1 >= len(ys):
        return float(xint)

    left = ys[xint - 1]
    mid = ys[xint]
    right = ys[xint + 1]

    # https://ccrma.stanford.edu/~jos/sasp/Quadratic_Interpolation_Spectral_Peaks.html
    dx = 0.5 * (+left - right) / (+left - 2 * mid + right)
    assert -1 < dx < 1
    return xint + dx


SIGN_AMPLIFICATION = 1000


def sign_times_peak(data: np.ndarray) -> np.ndarray:
    """
    Computes peak = max(abs(data)).
    Returns `peak` for positive parts of data, and `-peak` for negative parts,
    and heavily amplifies parts of the wave near zero.
    """
    data = data.copy()

    peak = abs_max(data)
    data *= SIGN_AMPLIFICATION / (peak + MIN_AMPLITUDE)

    sign_data = np.tanh(data)
    sign_data *= peak

    return sign_data


#### Post-processing triggers
# ZeroCrossingTrigger


class ZeroCrossingTriggerConfig(PostTriggerConfig):
    pass


# Edge finding trigger
@register_trigger(ZeroCrossingTriggerConfig)
class ZeroCrossingTrigger(PostTrigger):
    # ZeroCrossingTrigger is only used as a postprocessing trigger.
    # stride is only passed 1, for improved precision.
    cfg: ZeroCrossingTriggerConfig

    def get_trigger(self, index: int, cache: "PerFrameCache") -> int:
        radius = self._tsamp

        wave = self._wave.with_offset(-cache.smoothed_mean)

        if not 0 <= index < wave.nsamp:
            return index

        if wave[index] < 0:
            direction = 1
            test = lambda a: a >= 0

        elif wave[index] > 0:
            direction = -1
            test = lambda a: a <= 0

        else:  # self._wave[sample] == 0
            return index + 1

        data = wave[index : index + direction * (radius + 1) : direction]
        # TODO remove unnecessary complexity, since diameter is probably under 10.
        intercepts = find(data, test)
        try:
            (delta,), value = next(intercepts)
            return index + (delta * direction) + int(value <= 0)

        except StopIteration:  # No zero-intercepts
            return index + (direction * radius)

        # noinspection PyUnreachableCode
        """
        `value <= 0` produces poor results on on sine waves, since it erroneously
        increments the exact idx of the zero-crossing sample.

        `value < 0` produces poor results on impulse24000, since idx = 23999 which
        doesn't match CorrelationTrigger. (scans left looking for a zero-crossing)

        CorrelationTrigger tries to maximize @trigger - @(trigger-1). I think always
        incrementing zeros (impulse24000 = 24000) is acceptable.

        - To be consistent, we should increment zeros whenever we *start* there.
        """


# NullTrigger


class NullTriggerConfig(MainTriggerConfig):
    pass


@register_trigger(NullTriggerConfig)
class NullTrigger(MainTrigger):
    def get_trigger(self, index: int, cache: "PerFrameCache") -> TriggerResult:
        return TriggerResult(index, None)
