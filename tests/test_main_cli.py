"""Tests for main.py's CLI flags — the HUD must be opt-in, never automatic."""
import main


def test_hud_off_by_default():
    args = main.parse_args([])
    assert args.hud is False


def test_hud_flag_enables_it():
    args = main.parse_args(["--hud"])
    assert args.hud is True


def test_other_subsystems_on_by_default():
    args = main.parse_args([])
    assert args.no_telegram is False
    assert args.no_mobile is False
    assert args.no_proactive is False
