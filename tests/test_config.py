import unittest
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

class ConfigTests(unittest.TestCase):
    def test_config_has_latency_controls(self):
        cfg = yaml.safe_load((ROOT / 'config/device.yaml').read_text())
        self.assertGreaterEqual(cfg['frame_skip'], 1)
        self.assertLessEqual(cfg['confidence'], 1)
        self.assertGreaterEqual(cfg['max_people_per_report'], 3)

    def test_no_gender_or_age_classifier(self):
        source = (ROOT / 'src/app.py').read_text()
        self.assertNotIn('gender', source.lower())
        self.assertNotIn('age_classifier', source.lower())

if __name__ == '__main__': unittest.main()
