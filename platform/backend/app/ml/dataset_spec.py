"""Describe what a dataset *is*: sampling rate, window, and channel roles.

Feature families are built from a :class:`DatasetSpec` instead of hard-coded
global constants, so imported datasets (for example the MCC5 gearbox
benchmark) are described by their own manifest rather than by guessing from
channel counts or file names.

The A6 rotating-machinery datasets are kept as an explicit preset.  A dataset
uses the preset when its channel roles match the A6 layout, which keeps the
A6 experiment feature set available without treating every future dataset as
if it had A6 physics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class DatasetSpecError(ValueError):
    """Raised when a manifest cannot describe a usable dataset."""


class ChannelRole(str, Enum):
    """Physical quantity measured by a channel."""

    VIBRATION = "vibration"
    SPEED = "speed"
    TORQUE = "torque"
    CURRENT = "current"
    TEMPERATURE = "temperature"
    SIGNAL = "signal"

    @classmethod
    def parse(cls, value: object) -> "ChannelRole":
        if isinstance(value, cls):
            return value
        return _ROLE_ALIASES.get(str(value or "").strip().lower(), cls.SIGNAL)


_ROLE_ALIASES = {
    "vibration": ChannelRole.VIBRATION,
    "vib": ChannelRole.VIBRATION,
    "accel": ChannelRole.VIBRATION,
    "acceleration": ChannelRole.VIBRATION,
    "speed": ChannelRole.SPEED,
    "rpm": ChannelRole.SPEED,
    "torque": ChannelRole.TORQUE,
    "moment": ChannelRole.TORQUE,
    "current": ChannelRole.CURRENT,
    "temperature": ChannelRole.TEMPERATURE,
    "temp": ChannelRole.TEMPERATURE,
    "signal": ChannelRole.SIGNAL,
    "other": ChannelRole.SIGNAL,
}

# Roles that observe a vibration spectrum rather than a process quantity.
NON_ANALYSIS_ROLES = frozenset(
    {ChannelRole.SPEED, ChannelRole.TORQUE, ChannelRole.CURRENT, ChannelRole.TEMPERATURE}
)


@dataclass(frozen=True)
class ChannelSpec:
    """One channel of a dataset."""

    index: int
    name: str
    role: ChannelRole = ChannelRole.SIGNAL
    unit: str = ""
    source_column: str = ""
    #: short token used to build feature names; defaults to a slug of the name
    label: str = ""

    def to_metadata(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "role": self.role.value,
            "unit": self.unit,
            "source_column": self.source_column,
            "label": self.label,
        }

    @classmethod
    def from_mapping(cls, index: int, value: Any) -> "ChannelSpec":
        if isinstance(value, str):
            return cls(index=index, name=value)
        data = dict(value or {})
        name = str(data.get("name") or data.get("source_column") or f"通道 {index + 1}")
        return cls(
            index=int(data.get("index", index)),
            name=name,
            role=ChannelRole.parse(data.get("role")),
            unit=str(data.get("unit") or ""),
            source_column=str(data.get("source_column") or ""),
            label=str(data.get("label") or ""),
        )


@dataclass(frozen=True)
class DatasetSpec:
    """Sampling geometry and channel roles of one dataset version."""

    sample_rate_hz: float
    channels: tuple[ChannelSpec, ...]
    window: int = 0
    band_limit_hz: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise DatasetSpecError("数据集采样率必须为正数")
        if not self.channels:
            raise DatasetSpecError("数据集缺少通道定义；请重新导入并保留通道元数据")
        if self.band_limit_hz <= 0:
            raise DatasetSpecError("数据集分析带宽必须为正数")

    @property
    def channel_count(self) -> int:
        return len(self.channels)

    @property
    def analysis_channels(self) -> tuple[ChannelSpec, ...]:
        """Channels that are analysed in the frequency and envelope domains."""
        return tuple(channel for channel in self.channels if channel.role not in NON_ANALYSIS_ROLES)

    @property
    def is_a6_layout(self) -> bool:
        """True when the channel roles match the A6 rotating-machinery preset."""
        return self.channel_count == len(A6_CHANNELS) and tuple(
            channel.role for channel in self.channels
        ) == tuple(channel.role for channel in A6_CHANNELS)

    def feature_labels(self) -> tuple[str, ...]:
        """Stable, unique per-channel tokens used in feature names."""
        labels: list[str] = []
        for channel in self.channels:
            base = _slug(channel.label or channel.source_column or channel.name) or f"ch{channel.index}"
            label = base
            while label in labels:
                label = f"{base}_{channel.index}"
            labels.append(label)
        return tuple(labels)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "window": self.window,
            "band_limit_hz": self.band_limit_hz,
            "channel_count": self.channel_count,
            "channel_details": [channel.to_metadata() for channel in self.channels],
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> "DatasetSpec":
        channels = tuple(
            ChannelSpec.from_mapping(index, value)
            for index, value in enumerate(metadata.get("channel_details") or [])
        )
        return cls(
            sample_rate_hz=float(metadata.get("sample_rate_hz") or 0),
            channels=channels,
            window=int(metadata.get("window") or 0),
            band_limit_hz=float(metadata.get("band_limit_hz") or 0),
        )


def _slug(value: str) -> str:
    text = re.sub(r"\s+", "_", str(value).strip())
    return re.sub(r"[^\w\-.]+", "_", text, flags=re.UNICODE).strip("_")


def _positive_float(*values: object) -> float | None:
    for value in values:
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0:
            return number
    return None


# ---------------------------------------------------------------------------
# A6 preset
# ---------------------------------------------------------------------------

A6_MANIFEST_FORMAT = "a6_dataset_clean"
A6_SAMPLE_RATE_HZ = 5120.0
A6_BAND_LIMIT_HZ = 2000.0
A6_WINDOW = 2048

#: display name, feature-name label, role, unit
A6_CHANNEL_TABLE: tuple[tuple[str, str, ChannelRole, str], ...] = (
    ("Ch1 电机振动", "Ch1电机", ChannelRole.VIBRATION, "g"),
    ("Ch2 行星齿轮箱 x", "Ch2行星x", ChannelRole.VIBRATION, "g"),
    ("Ch3 行星齿轮箱 y", "Ch3行星y", ChannelRole.VIBRATION, "g"),
    ("Ch4 行星齿轮箱 z", "Ch4行星z", ChannelRole.VIBRATION, "g"),
    ("Ch5 电机扭矩", "Ch5扭矩", ChannelRole.TORQUE, "N·m"),
    ("Ch6 减速器 x", "Ch6减速x", ChannelRole.VIBRATION, "g"),
    ("Ch7 减速器 y", "Ch7减速y", ChannelRole.VIBRATION, "g"),
    ("Ch8 减速器 z", "Ch8减速z", ChannelRole.VIBRATION, "g"),
)

A6_CHANNELS: tuple[ChannelSpec, ...] = tuple(
    ChannelSpec(index=index, name=name, role=role, unit=unit, source_column=name, label=label)
    for index, (name, label, role, unit) in enumerate(A6_CHANNEL_TABLE)
)
A6_CHANNEL_NAMES: tuple[str, ...] = tuple(channel.name for channel in A6_CHANNELS)
A6_CHANNEL_LABELS: tuple[str, ...] = tuple(channel.label for channel in A6_CHANNELS)
A6_SPEC = DatasetSpec(
    sample_rate_hz=A6_SAMPLE_RATE_HZ,
    channels=A6_CHANNELS,
    window=A6_WINDOW,
    band_limit_hz=A6_BAND_LIMIT_HZ,
)


def _channels_from_overview(
    overview: Mapping[str, Any], channel_count: int | None
) -> tuple[ChannelSpec, ...]:
    raw = overview.get("channel_details") or overview.get("channels") or []
    if raw:
        return tuple(ChannelSpec.from_mapping(index, value) for index, value in enumerate(raw))
    declared = channel_count or int(overview.get("channel_count") or 0)
    if declared <= 0:
        return ()
    return tuple(
        ChannelSpec(index=index, name=f"通道 {index + 1}") for index in range(declared)
    )


def dataset_spec_from_manifest(
    manifest: Mapping[str, Any] | None,
    *,
    channel_count: int | None = None,
    default_sample_rate_hz: float | None = None,
    default_window: int | None = None,
) -> DatasetSpec:
    """Build a :class:`DatasetSpec` from a stored dataset manifest.

    ``channel_count`` lets callers that already opened a signal file describe
    datasets whose manifest predates channel metadata.  It is validated
    against the declared channels rather than silently overriding them.
    """
    data = dict(manifest or {})
    overview = dict(data.get("overview") or data)
    sample_rate = _positive_float(
        overview.get("sample_rate_hz"), overview.get("sampling_rate"), default_sample_rate_hz
    )
    if sample_rate is None:
        raise DatasetSpecError(
            "数据集没有声明采样率（sample_rate_hz）；请重新导入并填写采样率后再训练"
        )
    if data.get("format") == A6_MANIFEST_FORMAT:
        channels = A6_CHANNELS
    else:
        channels = _channels_from_overview(overview, channel_count)
    if not channels:
        raise DatasetSpecError("数据集缺少通道定义；请重新导入并保留通道元数据")
    if channel_count is not None and len(channels) != channel_count:
        raise DatasetSpecError(
            f"清单声明 {len(channels)} 个通道，但信号文件包含 {channel_count} 个通道"
        )
    spec = DatasetSpec(
        sample_rate_hz=sample_rate,
        channels=channels,
        window=int(overview.get("window") or default_window or 0),
        band_limit_hz=sample_rate / 2.0,
    )
    # A6-role datasets keep the A6 analysis band, however they were imported.
    if spec.is_a6_layout:
        spec = DatasetSpec(
            sample_rate_hz=spec.sample_rate_hz,
            channels=spec.channels,
            window=spec.window,
            band_limit_hz=min(A6_BAND_LIMIT_HZ, spec.sample_rate_hz / 2.0),
        )
    return spec


def dataset_spec_from_config(config: Mapping[str, Any], *, channel_count: int | None = None) -> DatasetSpec:
    """Build the dataset spec stored with a training job configuration."""
    return dataset_spec_from_manifest(
        config.get("dataset_manifest"),
        channel_count=channel_count,
        default_sample_rate_hz=_positive_float(config.get("sample_rate_hz")),
    )
