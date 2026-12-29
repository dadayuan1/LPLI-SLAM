"""Check the producer and consumer as distinct executables, with no shared header."""
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
PRODUCER = r"""
#include "fast_lio/src/DepthWriter.hpp"
#include <iostream>
int main() {
    std::vector<depth_transport::Pixel> data{{42,2.5f,1.f,-2.f,3.f},{204,3.f,4.f,5.f,6.f}};
    const auto path = depth_transport::write(66, 10000000123LL, 720, 540, data);
    if (path.empty()) return 1;
    std::cout << path;
}
"""
CONSUMER = r"""
#include "guide/DepthReader.hpp"
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    return depth_transport::read(argv[1], 66, 10000000123LL, 720, 540,
        [](const depth_transport::Pixel* data, size_t n) {
            return n == 2 && data[0].index == 42 && data[0].depth == 2.5f &&
                   data[0].wy == -2.f && data[1].index == 204 && data[1].wz == 6.f;
        }) ? 0 : 1;
}
"""


class TestDepthWire(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.writer, cls.reader = (Path(temp.name) / n for n in ("writer", "reader"))
        for exe, source in ((cls.writer, PRODUCER), (cls.reader, CONSUMER)):
            subprocess.run([os.environ.get("CXX") or "c++", "-std=c++17", "-I", ROOT / "src",
                            "-x", "c++", "-", "-o", exe], input=source, text=True, check=True)

    def exchange(self, *, corrupt=False):
        path = Path(subprocess.check_output([self.writer], text=True))
        self.addCleanup(path.unlink, missing_ok=True)
        content = path.read_bytes()
        self.assertEqual(len(content), 88)
        self.assertEqual(struct.unpack_from("<4Q4I", content),
                         (0x4c56494445505448, 66, 10000000123, 2, 720, 540, 1, 0))
        if corrupt:
            path.write_bytes(content[:-1])
        self.assertEqual(subprocess.run([self.reader, path]).returncode, int(corrupt))
        self.assertFalse(path.exists())

    def test_pair(self):
        self.exchange()

    def test_truncated(self):
        self.exchange(corrupt=True)


if __name__ == "__main__":
    unittest.main()
