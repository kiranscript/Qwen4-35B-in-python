"""Mains-power check shared by the benchmark commands (stdlib only, so it is cheap to import)."""

from __future__ import annotations

from pathlib import Path


def ac_power_online(power_root: Path = Path("/sys/class/power_supply")) -> bool | None:
    """Return whether mains power is connected, or ``None`` when the host exposes no mains supply."""
    states: list[bool] = []
    for supply in power_root.glob("*"):
        try:
            if (supply / "type").read_text(encoding="utf-8").strip() == "Mains":
                states.append((supply / "online").read_text(encoding="utf-8").strip() == "1")
        except OSError:
            continue
    return any(states) if states else None
