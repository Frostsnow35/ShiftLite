"""CLI 数据集文件名清洗的回归测试。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cli import _safe_filename  # noqa: E402


class SafeFilenameTest(unittest.TestCase):
    def test_timestamp_colon_is_replaced(self):
        self.assertEqual(
            _safe_filename("summer2winter_yosemite/testA/2010-09-07 12:23:20.jpg"),
            "2010-09-07 12_23_20.jpg",
        )

    def test_windows_invalid_chars_are_replaced(self):
        self.assertEqual(
            _safe_filename('a<b>c:d"e|f?g*h.jpg'),
            "a_b_c_d_e_f_g_h.jpg",
        )

    def test_normal_name_is_unchanged(self):
        self.assertEqual(_safe_filename("horse_01.jpg"), "horse_01.jpg")

    def test_trailing_dots_and_spaces_are_removed(self):
        self.assertEqual(_safe_filename("image. . "), "image")

    def test_empty_name_gets_fallback(self):
        self.assertEqual(_safe_filename("..."), "image.jpg")


if __name__ == "__main__":
    unittest.main()
