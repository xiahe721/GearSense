"""Legacy A6 dataset constants.

These describe the bundled A6 experiment data.  They are deliberately outside
``ml.dataset_spec``: no new dataset is detected as A6, no plan receives A6
bands or feature modes, and the wizard never offers compact features.  The
constants remain only to seed/display the old dataset and to read old artifacts.
"""

from __future__ import annotations

from app.ml.dataset_spec import ChannelRole, ChannelSpec, DatasetSpec

A6_MANIFEST_FORMAT = "a6_dataset_clean"
A6_SAMPLE_RATE_HZ = 5120.0
A6_BAND_LIMIT_HZ = 2000.0
A6_WINDOW = 2048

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
