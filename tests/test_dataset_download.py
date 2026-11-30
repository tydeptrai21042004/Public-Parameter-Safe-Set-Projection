"""Offline regression checks for dataset download recovery and integrity."""
import hashlib
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from watermark_pipeline.revision import data


class DatasetDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        fixture = self.root / 'fixture.zip'
        with zipfile.ZipFile(fixture, 'w') as archive:
            archive.writestr('val2017/000001.jpg', b'test fixture')
        self.content = fixture.read_bytes()
        self.target = self.root / 'coco.zip'
        for name, value in [('COCO_BYTES', len(self.content)),
                            ('COCO_SHA256', hashlib.sha256(self.content).hexdigest())]:
            patcher = patch.object(data, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(data.time, 'sleep')
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_valid_cache_reused(self):
        self.target.write_bytes(self.content)
        with patch.object(data, '_download') as download:
            self.assertEqual(data.ensure_archive('coco', self.target), self.target)
            download.assert_not_called()

    def test_mirror_preferred_and_corrupt_cache_replaced(self):
        self.target.write_bytes(b'broken')
        with patch.object(data, '_download', side_effect=lambda url, path: path.write_bytes(self.content)) as download:
            data.ensure_archive('coco', self.target)
            self.assertEqual(download.call_args.args[0], data.COCO_MIRROR)
        self.assertEqual(self.target.read_bytes(), self.content)
        self.assertFalse(self.target.with_suffix('.part').exists())

    def test_fallback_after_tls_failure(self):
        def download(url, path):
            if url == data.COCO_MIRROR:
                raise ssl.SSLCertVerificationError('hostname mismatch')
            path.write_bytes(self.content)
        with patch.object(data, '_download', side_effect=download) as mocked:
            data.ensure_archive('coco', self.target)
            self.assertEqual(mocked.call_count, 3)
        self.assertEqual(self.target.read_bytes(), self.content)

    def test_wrong_checksum_rejected_and_partial_removed(self):
        bad = bytearray(self.content)
        bad[0] ^= 1
        with patch.object(data, '_download', side_effect=lambda url, path: path.write_bytes(bad)):
            with self.assertRaisesRegex(RuntimeError, 'checksum'):
                data.ensure_archive('coco', self.target)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.target.with_suffix('.part').exists())

    def test_div2k_rejects_invalid_zip_then_retries(self):
        target = self.root / 'div2k.zip'
        def download(url, path):
            path.write_bytes(b'invalid' if download.calls == 0 else self.content)
            download.calls += 1
        download.calls = 0
        with patch.object(data, '_download', side_effect=download):
            data.ensure_archive('div2k', target)
        self.assertEqual(download.calls, 2)
        self.assertEqual(target.read_bytes(), self.content)


if __name__ == '__main__':
    unittest.main()
