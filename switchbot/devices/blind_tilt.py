"""Library to handle connection with Switchbot."""

from __future__ import annotations

import logging
from typing import Any

from switchbot.devices.device import (
    REQ_HEADER,
    SwitchbotSequenceDevice,
    update_after_operation,
)

from ..models import SwitchBotAdvertisement
from .base_cover import COVER_COMMAND, COVER_EXT_SUM_KEY, SwitchbotBaseCover

_LOGGER = logging.getLogger(__name__)


# On firmware >= 2.0 the main device of a group relays the 05 move and 00ff
# stop forms to its linked blinds; the 0101 and 0001 forms only act on the
# device itself. Sending both makes the second command retarget a move
# already in progress.
MOVE_KEY_LEGACY = f"{REQ_HEADER}{COVER_COMMAND}0101"
MOVE_KEY = f"{REQ_HEADER}{COVER_COMMAND}05"
# Defined here rather than taken from base_cover.STOP_KEYS so that changes
# made there for other covers cannot change which stop a blind tilt sends.
STOP_KEY_LEGACY = f"{REQ_HEADER}{COVER_COMMAND}0001"
STOP_KEY = f"{REQ_HEADER}{COVER_COMMAND}00ff"
GROUP_KEYS_MIN_FIRMWARE = 20
# Byte 6 of the 5702 basic info is motor travel, not tilt; this returns the
# run state in byte 1 and the tilt in byte 6.
POSITION_KEY = f"{REQ_HEADER}460100"


class SwitchbotBlindTilt(SwitchbotBaseCover, SwitchbotSequenceDevice):
    """Representation of a Switchbot Blind Tilt."""

    # The position of the blind is saved returned with 0 = closed down, 50 = open and 100 = closed up.
    # This is independent of the calibration of the blind.
    # The parameter 'reverse_mode' reverse these values,
    # if 'reverse_mode' = True, position = 0 equals closed up
    # and position = 100 equals closed down. The parameter is default set to False so that
    # the definition of position is the same as in Home Assistant.
    # This is opposite to the base class so needs to be overwritten.

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Switchbot Blind Tilt/woBlindTilt constructor."""
        self._reverse: bool = kwargs.pop("reverse_mode", False)
        self._firmware: int | None = None
        super().__init__(self._reverse, *args, **kwargs)

    def _flip(self, tilt: int) -> int:
        """Convert tilt between device scale and reverse_mode scale."""
        return (100 - tilt) if self._reverse else tilt

    def _should_update_on_sequence_change(self) -> bool:
        # Connecting while the blind moves competes with the app and other
        # clients; the advertisement after the move triggers the update.
        return not self._get_adv_value("inMotion")

    def _set_parsed_data(
        self, advertisement: SwitchBotAdvertisement, data: dict[str, Any]
    ) -> None:
        """Set data."""
        in_motion = data["inMotion"]
        previous_tilt = self._get_adv_value("tilt")
        new_tilt = data["tilt"]
        self._update_motion_direction(in_motion, previous_tilt, new_tilt)
        super()._set_parsed_data(advertisement, data)

    def _update_motion_direction(
        self, in_motion: bool, previous_tilt: int | None, new_tilt: int
    ) -> None:
        """Update opening/closing status based on movement."""
        if previous_tilt is None:
            return
        if in_motion is False:
            self._is_closing = self._is_opening = False
            return

        if new_tilt != previous_tilt:
            self._is_opening = new_tilt > previous_tilt
            self._is_closing = new_tilt < previous_tilt

    async def _firmware_keys(self, legacy: str, current: str) -> list[str]:
        """Return the command for the device firmware, or both if unknown."""
        if self._firmware is None and (data := await self._get_basic_info()):
            self._firmware = data[2]
        if self._firmware is None:
            return [legacy, current]
        return [current] if self._firmware >= GROUP_KEYS_MIN_FIRMWARE else [legacy]

    async def _move(self, position: int, speed: int = 255) -> bool:
        return await self._send_multiple_commands(
            await self._firmware_keys(
                f"{MOVE_KEY_LEGACY}{position:02x}",
                f"{MOVE_KEY}{speed:02x}{position:02x}",
            )
        )

    @update_after_operation
    async def open(self) -> bool:
        """Send open command."""
        self._is_opening = True
        self._is_closing = False
        return await self._move(50)

    @update_after_operation
    async def close_up(self) -> bool:
        """Send close up command."""
        self._is_opening = False
        self._is_closing = True
        return await self._move(100)

    @update_after_operation
    async def close_down(self) -> bool:
        """Send close down command."""
        self._is_opening = False
        self._is_closing = True
        return await self._move(0)

    @update_after_operation
    async def set_position(self, position: int, speed: int = 255) -> bool:
        """Send position command (0-100) to device."""
        return await self._move(self._flip(position), speed)

    @update_after_operation
    async def stop(self) -> bool:
        """Send stop command to device."""
        return await self._send_multiple_commands(
            await self._firmware_keys(STOP_KEY_LEGACY, STOP_KEY)
        )

    # The aim of this is to close to the nearest endpoint.
    # If we're open upwards we close up, if we're open downwards we close down.
    # If we're in the middle we default to close down as that seems to be the app's preference.
    @update_after_operation
    async def close(self) -> bool:
        """Send close command."""
        if self.get_position() > 50:
            return await self.close_up()
        return await self.close_down()

    def get_position(self) -> Any:
        """Return cached tilt (0-100) of Blind Tilt."""
        # To get actual tilt call update() first.
        return self._get_adv_value("tilt")

    async def get_basic_info(self) -> dict[str, Any] | None:
        """Get device basic settings."""
        if not (_data := await self._get_basic_info()):
            return None
        self._firmware = _data[2]

        _tilt: int | None = None
        _position = await self._send_command(POSITION_KEY)
        if _position and len(_position) >= 7 and _position[0] == 1:
            _tilt = max(min(_position[6], 100), 0)
        _moving = bool(_data[5] & 0b00000011)
        if _moving:
            _opening = bool(_data[5] & 0b00000010)
            _closing = not _opening and bool(_data[5] & 0b00000001)
            if _opening:
                _flag = bool(_data[5] & 0b00000001)
                _up = _flag if self._reverse else not _flag
            else:
                _ref = _tilt
                if _ref is None and (_cached := self.get_position()) is not None:
                    _ref = self._flip(_cached)
                _up = _ref is not None and (_ref < 50 if self._reverse else _ref > 50)

        return {
            "battery": _data[1],
            "firmware": _data[2] / 10.0,
            "light": bool(_data[4] & 0b00100000),
            "fault": bool(_data[4] & 0b00001000),
            "solarPanel": bool(_data[5] & 0b00001000),
            "calibration": bool(_data[5] & 0b00000100),
            "calibrated": bool(_data[5] & 0b00000100),
            "inMotion": _moving,
            "motionDirection": {
                "opening": _moving and _opening,
                "closing": _moving and _closing,
                "up": _moving and _up,
                "down": _moving and not _up,
            },
            "tilt": None if _tilt is None else self._flip(_tilt),
            "timers": _data[7],
        }

    async def get_extended_info_summary(self) -> dict[str, Any] | None:
        """Get extended info for all devices in chain."""
        _data = await self._send_command(key=COVER_EXT_SUM_KEY)

        if not _data:
            _LOGGER.error("%s: Unsuccessful, no result from device", self.name)
            return None

        if _data in (b"\x07", b"\x00"):
            _LOGGER.error("%s: Unsuccessful, please try again", self.name)
            return None

        self.ext_info_sum["device0"] = {
            "light": bool(_data[1] & 0b00100000),
        }

        return self.ext_info_sum
