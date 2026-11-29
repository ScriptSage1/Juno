"""The macOS Command+fn shortcut fires once per press and never with another modifier held."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from juno import hotkey  # noqa: E402


@unittest.skipUnless(hotkey.MAC, 'macOS only')
class FnCommandTests(unittest.TestCase):
    def test_fires_once_per_press(self):
        tap, hits = hotkey._MacFnCommand(), []
        tap.callback = lambda: hits.append(1)
        fn, command, shift = tap.FN, tap.COMMAND, 0x20000
        for flags in (fn, fn | command, fn | command, fn, fn | command, fn | command | shift, 0, fn | command):
            tap.cg = mock.Mock(CGEventGetFlags=mock.Mock(return_value=flags))
            tap._changed(None, 12, None, None)
        self.assertEqual(len(hits), 3)

    def test_display(self):
        self.assertEqual(hotkey.display('Ctrl+Fn'), '⌘fn')


if __name__ == '__main__':
    unittest.main()
