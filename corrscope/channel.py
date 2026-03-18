from enum import unique, auto
from os.path import abspath
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union, Dict, Any

import attr
from ruamel.yaml.comments import CommentedMap

from corrscope.config import (
    DumpableAttrs,
    Alias,
    CorrError,
    evolve_compat,
    TypedEnumDump,
)
from corrscope.triggers import MainTriggerConfig
from corrscope.util import coalesce
from corrscope.wave import Wave, Flatten, FlattenOrStr

if TYPE_CHECKING:
    from corrscope.corrscope import Config


class ChannelConfig(DumpableAttrs):
    wav_path: str
    trigger_wav_path: Optional[str] = None  # For external triggering
    label: str = ""

    # Supplying a dict inherits attributes from global trigger.
    # TODO test channel-specific triggers
    trigger: Union[MainTriggerConfig, Dict[str, Any], None] = attr.Factory(dict)

    # Multiplies how wide the window is, in milliseconds.
    trigger_width: int = 1
    render_width: int = 1

    # Overrides global amplification.
    amplification: Optional[float] = None

    # Stereo config
    trigger_stereo: Optional[FlattenOrStr] = None
    render_stereo: Optional[FlattenOrStr] = None

    line_color: Optional[str] = None
    color_by_pitch: Optional[bool] = None
    stereo_bars: Optional[bool] = None

    # region Legacy Fields
    trigger_width_ratio = Alias("trigger_width")
    render_width_ratio = Alias("render_width")
    # endregion


@unique
class DefaultLabel(TypedEnumDump):
    NoLabel = 0
    FileName = auto()
    Number = auto()


from enum import unique, auto
from os.path import abspath
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union, Dict, Any

import attr
from ruamel.yaml.comments import CommentedMap

from corrscope.config import (
    DumpableAttrs,
    Alias,
    CorrError,
    evolve_compat,
    TypedEnumDump,
)
from corrscope.triggers import MainTriggerConfig
from corrscope.util import coalesce
from corrscope.wave import Wave, Flatten, FlattenOrStr

if TYPE_CHECKING:
    from corrscope.corrscope import Config


class ChannelConfig(DumpableAttrs):
    wav_path: str
    trigger_wav_path: Optional[str] = None  # For external triggering
    label: str = ""

    # Supplying a dict inherits attributes from global trigger.
    # TODO test channel-specific triggers
    trigger: Union[MainTriggerConfig, Dict[str, Any], None] = attr.Factory(dict)

    # Multiplies how wide the window is, in milliseconds.
    trigger_width: int = 1
    render_width: int = 1

    # Overrides global amplification.
    amplification: Optional[float] = None

    # Stereo config
    trigger_stereo: Optional[FlattenOrStr] = None
    render_stereo: Optional[FlattenOrStr] = None

    line_color: Optional[str] = None
    color_by_pitch: Optional[bool] = None
    stereo_bars: Optional[bool] = None

    # region Legacy Fields
    trigger_width_ratio = Alias("trigger_width")
    render_width_ratio = Alias("render_width")
    # endregion


@unique
class DefaultLabel(TypedEnumDump):
    NoLabel = 0
    FileName = auto()
    Number = auto()


class Channel:
    _render_samp: int
    _trigger_stride: int
    render_stride: int

    def __init__(self, cfg: ChannelConfig, corr_cfg: 'Config', channel_idx:
        int=0):
        """channel_idx counts from 0."""
        self.cfg = cfg
        self.corr_cfg = corr_cfg
        self.channel_idx = channel_idx

        # Get sample rate from global config
        self.sample_rate = corr_cfg.sample_rate

        # Load wave data
        self.wave = Wave(abspath(cfg.wav_path))

        # Compute render samples and strides
        # render_width is a multiplier, so we multiply the base width by it
        # The base render width is determined by the global config
        self._render_samp = int(corr_cfg.render * cfg.render_width)
        self.render_stride = self._render_samp

        # Compute trigger stride
        # trigger_width is a multiplier for the trigger window width
        self._trigger_stride = int(corr_cfg.trigger * cfg.trigger_width)

        # Get stereo configuration, falling back to global if not specified
        self._render_stereo = coalesce(cfg.render_stereo, corr_cfg.render_stereo)

    def get_render_around(self, trigger_sample: int):
        """Get render data around a trigger sample.
        
        Returns a Flatten object containing the audio data centered around
        the trigger sample, with length equal to _render_samp.
        """
        start = trigger_sample - self._render_samp // 2
        end = start + self._render_samp
        
        # Clamp to valid range
        start = max(0, start)
        end = min(len(self.wave), end)
        
        # Get the data and apply stereo configuration
        data = self.wave[start:end]
        
        # Apply amplification if specified
        if self.cfg.amplification is not None:
            data = data * self.cfg.amplification
        
        # Apply stereo configuration
        if self._render_stereo is not None:
            return self._render_stereo.flatten(data)
        
        return Flatten(data)

    def get_render_stereo(self, trigger_sample: int):
        """Get stereo render data around a trigger sample.
        
        Returns the render data as a stereo (2-channel) Flatten object.
        """
        render_data = self.get_render_around(trigger_sample)
        
        # Ensure stereo output
        if render_data.is_stereo:
            return render_data
        
        # Convert mono to stereo if needed
        return render_data.to_stereo()
