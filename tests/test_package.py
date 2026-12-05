import hfo


def test_window_is_two_seconds():
    assert hfo.WINDOW_SAMPLES / hfo.FS == 2.0
