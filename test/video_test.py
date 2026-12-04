import gc
import unittest
import sys
import pygame

from pygame._sdl2 import video


class VideoModuleTest(unittest.TestCase):
    default_caption = "pygame window"

    @unittest.skipIf(
        not (sys.maxsize > 2**32),
        "32 bit SDL 2.0.16 has an issue.",
    )
    def test_renderer_set_viewport(self):
        """works."""
        window = video.Window(title=self.default_caption, size=(800, 600))
        renderer = video.Renderer(window=window)
        renderer.logical_size = (1920, 1080)
        rect = pygame.Rect(0, 0, 1920, 1080)
        renderer.set_viewport(rect)
        self.assertEqual(renderer.get_viewport(), (0, 0, 1920, 1080))

    def test_from_display_module_event_window(self):
        """event.window never points at a freed borrowed Window."""
        pygame.display.init()
        try:
            pygame.display.set_mode((100, 100), pygame.RESIZABLE)
            window = video.Window.from_display_module()
            self.assertIs(video.Window.from_display_module(), window)
            del window
            gc.collect()
            junk = [bytearray(48) for _ in range(20000)]  # reuse freed memory
            pygame.event.clear()
            pygame.display.set_mode((120, 110), pygame.RESIZABLE)
            for event in pygame.event.get():
                if hasattr(event, "window"):
                    self.assertIsNone(event.window)
        finally:
            pygame.display.quit()


if __name__ == "__main__":
    unittest.main()
