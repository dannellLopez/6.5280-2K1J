import gc
from pathlib import Path
import tempfile
import unittest
import weakref

from emulayer import Buttons, Emulator

ROM = Path(__file__).resolve().parent / 'fixtures/test.gba'


@unittest.skipUnless((Path(__file__).resolve().parent.parent / "build/emulayer-worker").exists(),
                     "Build the mGBA worker to run emulator integration tests")
class EmulatorTests(unittest.TestCase):
    def setUp(self):
        self.game = Emulator(ROM)
        self.addCleanup(self.game.close)
        # Allow the tiny ROM to finish initial setup and draw its first full frame.
        for _ in range(12):
            self.game.advance(0)

    def test_independent_paths_and_deterministic_replay(self):
        base = self.game.head
        pixels = base.frame().pixels
        a = base.branch(Buttons.A)
        for _ in range(8):
            a = a.branch(Buttons.RIGHT | Buttons.A)
        expected = a.frame().pixels
        other = base.branch(Buttons.B)
        for _ in range(8):
            other = other.branch(Buttons.LEFT | Buttons.B)
        self.assertTrue(expected != other.frame().pixels)
        self.assertEqual(base.frame().pixels, pixels)
        self.assertIs(self.game.head, base)
        # Drop all speculative objects so this replay cannot hit the weak cache.
        del a, other
        gc.collect()
        replay = base.branch(Buttons.A)
        for _ in range(8):
            replay = replay.branch(Buttons.RIGHT | Buttons.A)
        self.assertTrue(expected == replay.frame().pixels)
        self.assertEqual(replay.frame_index, base.frame_index + 9)

    def test_commit_reuse_and_stale_path(self):
        base = self.game.head
        predicted = base.branch(Buttons.UP)
        child = predicted.branch(Buttons.A)
        sibling = base.branch(Buttons.DOWN)
        self.assertIs(self.game.advance(Buttons.UP), predicted)
        self.assertIs(self.game.commit(child), child)
        with self.assertRaises(ValueError):
            self.game.commit(sibling)

    def test_button_bits_and_colors(self):
        state = self.game.head
        for _ in range(3):
            state = state.branch(Buttons.A | Buttons.UP | Buttons.DOWN)
        frame = state.frame()
        self.assertEqual((frame.width, frame.height, frame.pixel_format), (240, 160, 'RGB888'))
        self.assertEqual(len(frame.pixels), 240 * 160 * 3)
        self.assertTrue(b'\xff\x00\x00' in frame.pixels)  # A draws red, not blue.
        # All three buttons reach the ROM, including opposite directions.
        for bit in (0, 6, 7):
            offset = (2 * 240 + bit * 24 + 2) * 3
            self.assertEqual(frame.pixels[offset:offset+3], b'\xff\xff\xff')
        offset = (2 * 240 + 24 + 2) * 3
        self.assertEqual(frame.pixels[offset:offset+3], b'\0\0\0')
        with self.assertRaises(ValueError):
            state.branch(1024)

    def test_checkpoint_replay_in_new_process(self):
        state = self.game.advance(Buttons.A)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'state.zip'
            state.save_checkpoint(path)
            expected = state.branch(Buttons.RIGHT).branch(Buttons.B).frame().pixels
            with Emulator(ROM) as second:
                restored = second.load_checkpoint(path)
                self.assertIsNone(restored.parent)
                self.assertEqual(restored.frame_index, state.frame_index)
                self.assertEqual(restored.frame().pixels, state.frame().pixels)
                actual = restored.branch(Buttons.RIGHT).branch(Buttons.B).frame().pixels
                self.assertEqual(actual, expected)
                with self.assertRaises(ValueError):
                    self.game.commit(restored)
            png = Path(tmp) / 'frame.png'
            state.frame().save_png(png)
            self.assertTrue(png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))

    def test_discarded_branch_collected(self):
        child = self.game.head.branch(Buttons.LEFT)
        reference = weakref.ref(child)
        del child
        gc.collect()
        self.assertIsNone(reference())

    def test_close(self):
        self.game.close()
        self.game.close()
        self.assertIsNotNone(self.game._process.poll())
        with self.assertRaises(RuntimeError):
            self.game.head.branch(0)


if __name__ == '__main__':
    unittest.main()
