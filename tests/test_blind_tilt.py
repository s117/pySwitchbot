from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bleak.backends.device import BLEDevice

from switchbot import SwitchBotAdvertisement, SwitchbotModel
from switchbot.devices import blind_tilt
from switchbot.devices.base_cover import COVER_EXT_SUM_KEY
from switchbot.devices.blind_tilt import STOP_KEY, STOP_KEY_LEGACY

from .test_adv_parser import generate_ble_device


def move_key(position: int) -> str:
    """Return the move command for firmware >= 2.0."""
    return f"{blind_tilt.MOVE_KEY}ff{position:02x}"


def legacy_move_key(position: int) -> str:
    """Return the move command for firmware < 2.0."""
    return f"{blind_tilt.MOVE_KEY_LEGACY}{position:02x}"


def basic_info_reply(firmware: int = 23, motion: int = 0) -> bytes:
    """Return a 5702 reply; motion sets the moving bits of byte 5."""
    return bytes([1, 100, firmware, 2, 0xC0, 0x0C | motion, 0x21, 0])


def position_reply(tilt: int, status: int = 0) -> bytes:
    """Return a POSITION_KEY reply: run status in byte 1, tilt in byte 6."""
    # Byte 7 is the move target on devices; 0x7F keeps it distinct from tilt.
    return bytes([1, status, 0, 0xC1, 0, 0xC1, tilt, 0x7F])


def create_device_for_command_testing(
    position=50, calibration=True, reverse_mode=False, basic_info=basic_info_reply(23)
):
    ble_device = generate_ble_device("aa:bb:cc:dd:ee:ff", "any")
    curtain_device = blind_tilt.SwitchbotBlindTilt(
        ble_device, reverse_mode=reverse_mode
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, position, calibration)
    )
    curtain_device._send_multiple_commands = AsyncMock()
    curtain_device._get_basic_info = AsyncMock(return_value=basic_info)
    curtain_device.update = AsyncMock()
    return curtain_device


def make_advertisement_data(
    ble_device: BLEDevice, in_motion: bool, position: int, calibration: bool = True
):
    """Set advertisement data with defaults."""
    return SwitchBotAdvertisement(
        address="aa:bb:cc:dd:ee:ff",
        data={
            "rawAdvData": b"c\xc0X\x00\x11\x04",
            "data": {
                "calibration": calibration,
                "battery": 88,
                "inMotion": in_motion,
                "tilt": position,
                "lightLevel": 1,
                "deviceChain": 1,
            },
            "isEncrypted": False,
            "model": "c",
            "modelFriendlyName": "Curtain",
            "modelName": SwitchbotModel.CURTAIN,
        },
        device=ble_device,
        rssi=-80,
        active=True,
    )


def test_command_helpers_match_device_protocol():
    """Pin the helpers to the bytes verified on firmware 2.3 blinds."""
    assert move_key(50) == "570f450105ff32"
    assert legacy_move_key(50) == "570f4501010132"
    assert STOP_KEY == "570f450100ff"
    assert STOP_KEY_LEGACY == "570f45010001"
    assert blind_tilt.POSITION_KEY == "570f460100"


@pytest.mark.asyncio
async def test_open():
    blind_device = create_device_for_command_testing()
    await blind_device.open()
    blind_device._send_multiple_commands.assert_awaited_once_with([move_key(50)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("position", "key"),
    [(5, move_key(0)), (55, move_key(100))],
)
async def test_close(position, key):
    blind_device = create_device_for_command_testing(position=position)
    await blind_device.close()
    blind_device._send_multiple_commands.assert_awaited_once_with([key])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("firmware", "keys"),
    [
        (23, [move_key(30)]),
        (19, [legacy_move_key(30)]),
        (None, [legacy_move_key(30), move_key(30)]),
    ],
)
async def test_set_position_sends_one_command_for_firmware(firmware, keys):
    blind_device = create_device_for_command_testing(
        basic_info=None if firmware is None else basic_info_reply(firmware)
    )
    await blind_device.set_position(30)
    blind_device._send_multiple_commands.assert_awaited_once_with(keys)


@pytest.mark.asyncio
async def test_set_position_reverse_mode():
    blind_device = create_device_for_command_testing(reverse_mode=True)
    await blind_device.set_position(30)
    blind_device._send_multiple_commands.assert_awaited_once_with([move_key(70)])


@pytest.mark.asyncio
async def test_firmware_is_cached():
    blind_device = create_device_for_command_testing()
    await blind_device.set_position(30)
    await blind_device.set_position(40)
    blind_device._get_basic_info.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("firmware", "keys"),
    [
        (23, [STOP_KEY]),
        (19, [STOP_KEY_LEGACY]),
        (None, [STOP_KEY_LEGACY, STOP_KEY]),
    ],
)
async def test_stop_sends_one_command_for_firmware(firmware, keys):
    blind_device = create_device_for_command_testing(
        basic_info=None if firmware is None else basic_info_reply(firmware)
    )
    await blind_device.stop()
    blind_device._send_multiple_commands.assert_awaited_once_with(keys)


@pytest.mark.asyncio
async def test_get_basic_info_returns_none_when_no_data():
    blind_device = create_device_for_command_testing()
    blind_device._get_basic_info = AsyncMock(return_value=None)

    assert await blind_device.get_basic_info() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reverse_mode", "data", "result"),
    [
        (
            False,
            bytes([0, 1, 10, 2, 255, 255, 50, 4]),
            [1, 1, 1, 1, 1, True, False, False, True, 50, 4],
        ),
        (
            False,
            bytes([0, 1, 10, 2, 0, 0, 50, 4]),
            [1, 1, 0, 0, 0, False, False, False, False, 50, 4],
        ),
        (
            False,
            bytes([0, 1, 10, 2, 0, 1, 50, 4]),
            [1, 1, 0, 0, 1, False, True, False, True, 50, 4],
        ),
        (
            True,
            bytes([0, 1, 10, 2, 255, 255, 50, 4]),
            [1, 1, 1, 1, 1, True, False, True, False, 50, 4],
        ),
        (
            True,
            bytes([0, 1, 10, 2, 0, 0, 50, 4]),
            [1, 1, 0, 0, 0, False, False, False, False, 50, 4],
        ),
        (
            True,
            bytes([0, 1, 10, 2, 0, 1, 50, 4]),
            [1, 1, 0, 0, 1, False, True, False, True, 50, 4],
        ),
    ],
)
async def test_get_basic_info(reverse_mode, data, result):
    blind_device = create_device_for_command_testing(reverse_mode=reverse_mode)
    blind_device._get_basic_info = AsyncMock(return_value=data)
    blind_device._send_command = AsyncMock(return_value=position_reply(50))

    info = await blind_device.get_basic_info()
    assert info["battery"] == result[0]
    assert info["firmware"] == result[1]
    assert info["light"] == result[2]
    assert info["fault"] == result[2]
    assert info["solarPanel"] == result[3]
    assert info["calibration"] == result[3]
    assert info["calibrated"] == result[3]
    assert info["inMotion"] == result[4]
    assert info["motionDirection"]["opening"] == result[5]
    assert info["motionDirection"]["closing"] == result[6]
    assert info["motionDirection"]["up"] == result[7]
    assert info["motionDirection"]["down"] == result[8]
    assert info["tilt"] == result[9]
    assert info["timers"] == result[10]


@pytest.mark.asyncio
async def test_get_extended_info_summary_sends_command():
    blind_device = create_device_for_command_testing()
    blind_device._send_command = AsyncMock()
    await blind_device.get_extended_info_summary()
    blind_device._send_command.assert_awaited_once_with(key=COVER_EXT_SUM_KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("data_value", [(None), (b"\x07"), (b"\x00")])
async def test_get_extended_info_summary_returns_none_when_bad_data(data_value):
    blind_device = create_device_for_command_testing()
    blind_device._send_command = AsyncMock(return_value=data_value)
    assert await blind_device.get_extended_info_summary() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "result"), [(bytes([0, 0]), False), (bytes([0, 255]), True)]
)
async def test_get_extended_info_summary(data, result):
    blind_device = create_device_for_command_testing()
    blind_device._send_command = AsyncMock(return_value=data)
    ext_result = await blind_device.get_extended_info_summary()
    assert ext_result["device0"]["light"] == result


@pytest.mark.parametrize("reverse_mode", [(True), (False)])
def test_device_passive_opening(reverse_mode):
    """Test passive opening advertisement."""
    ble_device = generate_ble_device("aa:bb:cc:dd:ee:ff", "any")
    curtain_device = blind_tilt.SwitchbotBlindTilt(
        ble_device, reverse_mode=reverse_mode
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 0)
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 10)
    )

    assert curtain_device.is_opening() is True
    assert curtain_device.is_closing() is False


@pytest.mark.parametrize("reverse_mode", [(True), (False)])
def test_device_passive_closing(reverse_mode):
    """Test passive closing advertisement."""
    ble_device = generate_ble_device("aa:bb:cc:dd:ee:ff", "any")
    curtain_device = blind_tilt.SwitchbotBlindTilt(
        ble_device, reverse_mode=reverse_mode
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 100)
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 90)
    )

    assert curtain_device.is_opening() is False
    assert curtain_device.is_closing() is True


@pytest.mark.parametrize("reverse_mode", [(True), (False)])
def test_device_passive_opening_then_stop(reverse_mode):
    """Test passive stopped after opening advertisement."""
    ble_device = generate_ble_device("aa:bb:cc:dd:ee:ff", "any")
    curtain_device = blind_tilt.SwitchbotBlindTilt(
        ble_device, reverse_mode=reverse_mode
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 0)
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 10)
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, False, 10)
    )

    assert curtain_device.is_opening() is False
    assert curtain_device.is_closing() is False


@pytest.mark.parametrize("reverse_mode", [(True), (False)])
def test_device_passive_closing_then_stop(reverse_mode):
    """Test passive stopped after closing advertisement."""
    ble_device = generate_ble_device("aa:bb:cc:dd:ee:ff", "any")
    curtain_device = blind_tilt.SwitchbotBlindTilt(
        ble_device, reverse_mode=reverse_mode
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 100)
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, True, 90)
    )
    curtain_device.update_from_advertisement(
        make_advertisement_data(ble_device, False, 90)
    )

    assert curtain_device.is_opening() is False
    assert curtain_device.is_closing() is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("reverse_mode", "tilt"), [(False, 40), (True, 60)])
async def test_get_basic_info_tilt_from_position_query(reverse_mode, tilt):
    blind_device = create_device_for_command_testing(reverse_mode=reverse_mode)
    blind_device._send_command = AsyncMock(return_value=position_reply(40))

    info = await blind_device.get_basic_info()

    blind_device._send_command.assert_awaited_once_with(blind_tilt.POSITION_KEY)
    assert info["tilt"] == tilt


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [None, b"\x07", b"\x01\x00"])
async def test_get_basic_info_keeps_advertised_tilt_without_position(reply):
    blind_device = create_device_for_command_testing(position=40)
    blind_device._send_command = AsyncMock(return_value=reply)

    info = await blind_device.get_basic_info()
    assert info["tilt"] is None

    blind_device._update_parsed_data(info)
    assert blind_device.get_position() == 40


@pytest.mark.asyncio
async def test_get_basic_info_caches_firmware():
    blind_device = create_device_for_command_testing(basic_info=basic_info_reply(19))
    blind_device._send_command = AsyncMock(return_value=None)

    await blind_device.get_basic_info()
    await blind_device.stop()

    blind_device._get_basic_info.assert_awaited_once()
    blind_device._send_multiple_commands.assert_awaited_once_with([STOP_KEY_LEGACY])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reverse_mode", "reply", "cached", "up"),
    [
        (False, position_reply(60, status=1), 40, True),
        (False, position_reply(40, status=1), 60, False),
        (True, position_reply(40, status=1), 60, True),
        (False, None, 60, True),
        (True, None, 60, True),
    ],
)
async def test_get_basic_info_closing_direction(reverse_mode, reply, cached, up):
    """Without a position reply, the cached get_position() value is used."""
    blind_device = create_device_for_command_testing(
        position=cached, reverse_mode=reverse_mode
    )
    blind_device._get_basic_info = AsyncMock(return_value=basic_info_reply(motion=0b01))
    blind_device._send_command = AsyncMock(return_value=reply)

    info = await blind_device.get_basic_info()

    assert info["motionDirection"]["closing"] is True
    assert info["motionDirection"]["up"] is up
    assert info["motionDirection"]["down"] is not up


def _sequence_advertisement(ble_device, in_motion, sequence_number):
    adv = make_advertisement_data(ble_device, in_motion, 50)
    adv.data["data"]["sequence_number"] = sequence_number
    return adv


@pytest.mark.parametrize(("in_motion", "updates"), [(True, 0), (False, 1)])
def test_sequence_change_update_skipped_while_moving(in_motion, updates):
    ble_device = generate_ble_device("aa:bb:cc:dd:ee:ff", "any")
    blind_device = blind_tilt.SwitchbotBlindTilt(ble_device)
    blind_device.update = MagicMock()
    with patch("switchbot.devices.device.create_background_task") as mock_task:
        blind_device.update_from_advertisement(
            _sequence_advertisement(ble_device, False, 1)
        )
        mock_task.reset_mock()
        blind_device.update_from_advertisement(
            _sequence_advertisement(ble_device, in_motion, 2)
        )
    assert mock_task.call_count == updates
