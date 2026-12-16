import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.http_checkpoint_download import download_blob


class Response:
    def __init__(self, payload, headers, status=206):
        self.payload = payload
        self.headers = headers
        self.status_code = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size):
        for start in range(0, len(self.payload), chunk_size):
            yield self.payload[start:start + chunk_size]


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.blob = Path(self.directory.name) / 'blob'
        self.data = b'checkpoint payload' * 8192
        self.digest = hashlib.sha256(self.data).hexdigest()

    def response(self, url, *, headers, **kwargs):
        start, end = map(int, headers['Range'].removeprefix('bytes=').split('-'))
        return Response(self.data[start:end + 1],
                        {'Content-Range': f'bytes {start}-{end}/{len(self.data)}'})

    def test_verified_cached_blob_does_not_use_network(self):
        self.blob.write_bytes(self.data)
        with patch('scripts.http_checkpoint_download.requests.get') as get:
            self.assertEqual(download_blob('https://example.invalid/file', self.blob,
                                          len(self.data), self.digest), self.blob)
            get.assert_not_called()

    def test_sparse_partial_is_repaired_and_verified(self):
        partial = self.blob.with_name('blob.incomplete')
        with partial.open('wb') as stream:
            stream.truncate(len(self.data))
            stream.write(self.data[:4096])
        with patch('scripts.http_checkpoint_download.requests.get', side_effect=self.response):
            download_blob('https://example.invalid/file', self.blob, len(self.data), self.digest)
        self.assertEqual(self.blob.read_bytes(), self.data)
        self.assertFalse(partial.exists())

    def test_server_ignoring_range_never_publishes_blob(self):
        with patch('scripts.http_checkpoint_download.requests.get',
                   return_value=Response(self.data, {}, status=200)), \
             patch('scripts.http_checkpoint_download.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'five attempts'):
                download_blob('https://example.invalid/file', self.blob,
                              len(self.data), self.digest)
        self.assertFalse(self.blob.exists())

    def test_direct_download_disables_environment_proxy(self):
        with patch('scripts.http_checkpoint_download.requests.Session') as factory:
            session = factory.return_value.__enter__.return_value
            session.get.side_effect = self.response
            download_blob('https://example.invalid/file', self.blob,
                          len(self.data), self.digest, use_environment_proxy=False)
            self.assertIs(session.trust_env, False)
            self.assertTrue(session.get.called)
        self.assertEqual(self.blob.read_bytes(), self.data)

    def test_wrong_checksum_never_publishes_blob(self):
        with patch('scripts.http_checkpoint_download.requests.get', side_effect=self.response):
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                download_blob('https://example.invalid/file', self.blob,
                              len(self.data), '0' * 64)
        self.assertFalse(self.blob.exists())
        self.assertTrue(list(self.blob.parent.glob('*.quarantine_*')))


if __name__ == '__main__':
    unittest.main()
