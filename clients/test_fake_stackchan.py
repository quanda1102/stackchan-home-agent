import importlib.util
import struct
import sys
import unittest
import wave
from io import BytesIO
from pathlib import Path


SCRIPT = Path(__file__).with_name("fake_stackchan.py")
SPEC = importlib.util.spec_from_file_location("fake_stackchan", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load fake_stackchan.py")
CLIENT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CLIENT
SPEC.loader.exec_module(CLIENT)


def wav_bytes(samples: list[int], rate: int) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return output.getvalue()


class AudioTests(unittest.TestCase):
    def test_wav_parse_and_resample(self) -> None:
        samples = list(range(800))
        parsed, rate = CLIENT.parse_wav_mono16(wav_bytes(samples, 8_000))
        self.assertEqual(parsed, samples)
        self.assertEqual(rate, 8_000)
        self.assertEqual(len(CLIENT.resample_mono(parsed, rate, 16_000)), 1_600)

    def test_opus_packets_match_stackchan_frame_size(self) -> None:
        codec = CLIENT.OpusCodec()
        try:
            packets = codec.encode([100] * 960)
            self.assertEqual(len(packets), 1)
            self.assertGreater(len(packets[0]), 0)
            decoded = codec.decode(packets[0])
            self.assertEqual(len(decoded), 1_440)
        finally:
            codec.close()


if __name__ == "__main__":
    unittest.main()
