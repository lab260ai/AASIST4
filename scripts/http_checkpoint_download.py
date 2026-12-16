"""Verified HTTP range downloads, including repair of sparse stalled Xet files."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import errno
import hashlib
import os
from pathlib import Path
import re
import time

import requests

CHUNK = 16 * 1024**2


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sparse_ranges(path, size):
    fd = os.open(path, os.O_RDONLY); position = 0; holes = []
    try:
        while position < size:
            try:
                data = os.lseek(fd, position, os.SEEK_DATA)
            except OSError as exc:
                if exc.errno == errno.ENXIO:
                    data = size
                elif exc.errno in (errno.EINVAL, errno.ENOTSUP):
                    return [(0, size)]
                else:
                    raise
            if data > position:
                holes.append((position, min(data, size)))
            if data >= size:
                break
            position = os.lseek(fd, data, os.SEEK_HOLE)
    finally:
        os.close(fd)
    # A little overlap reduces requests without trusting unwritten zero holes.
    merged = []
    for start, end in holes:
        if merged and start - merged[-1][1] <= 128 * 1024 and end - merged[-1][0] <= CHUNK:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [(start, min(start + CHUNK, end)) for left, end in merged for start in range(left, end, CHUNK)]


def download_blob(url, blob, size, expected_sha256, progress=lambda **kwargs: None,
                  *, use_environment_proxy=True):
    """Publish a cache blob only after checking exact length and SHA256."""
    blob = Path(blob); blob.parent.mkdir(parents=True, exist_ok=True)
    if blob.exists() and blob.stat().st_size == size and sha256(blob) == expected_sha256:
        return blob
    partial = blob.with_name(blob.name + '.incomplete')
    if partial.exists() and partial.stat().st_size == size:
        progress(phase='checking_existing_file')
        if sha256(partial) == expected_sha256:
            partial.replace(blob); return blob
    for attempt in range(2):
        if attempt or (partial.exists() and partial.stat().st_size > size):
            backup = partial.with_name(partial.name + f'.quarantine_{time.time_ns()}')
            if partial.exists():partial.replace(backup)
        fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o600)
        os.ftruncate(fd, size)
        ranges = sparse_ranges(partial, size) or [(s, min(s + CHUNK, size)) for s in range(0, size, CHUNK)]
        total_bytes = sum(end-start for start,end in ranges)
        progress(phase='http_ranges', ranges_total=len(ranges), ranges_completed=0, range_bytes_total=total_bytes)

        def fetch_with_retries(bounds, get):
            start, end = bounds
            for retry in range(5):
                try:
                    # A fresh resolve URL avoids stale/expired signed Xet URLs.
                    request_url = url + f'?download=true&range_start={start}&retry={time.time_ns()}'
                    with get(request_url, headers={'Range': f'bytes={start}-{end-1}',
                            'Accept-Encoding': 'identity'}, stream=True, timeout=(30, 90)) as response:
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                        if response.status_code != 206 or not match or tuple(map(int, match.groups())) != (start, end-1, size):
                            raise RuntimeError(f'Unexpected HTTP range response: status {response.status_code}')
                        position = start
                        for chunk in response.iter_content(chunk_size=1024**2):
                            if position + len(chunk) > end:
                                raise RuntimeError('HTTP range exceeded the requested length')
                            view = memoryview(chunk)
                            while view:
                                written = os.pwrite(fd, view, position)
                                if written <= 0:raise OSError('Short cache-file write')
                                position += written; view = view[written:]
                        if position != end:
                            raise RuntimeError('Truncated HTTP range')
                    return end-start
                except (requests.RequestException, RuntimeError):
                    if retry == 4:raise RuntimeError(f'Range {start}:{end} failed after five attempts') from None
                    time.sleep(min(2**retry, 8))

        def fetch(bounds):
            if use_environment_proxy:
                return fetch_with_retries(bounds, requests.get)
            # The server has direct CDN access. The environment proxy throttles
            # large responses, so bypass it only when the caller opts in.
            with requests.Session() as session:
                session.trust_env = False
                return fetch_with_retries(bounds, session.get)
        completed = done_bytes = 0
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(fetch, bounds) for bounds in ranges]
                for future in as_completed(futures):
                    done_bytes += future.result(); completed += 1
                    progress(phase='http_ranges', ranges_total=len(ranges), ranges_completed=completed,
                             range_bytes_total=total_bytes, range_bytes_received=done_bytes)
            os.fsync(fd)
        finally:
            os.close(fd)
        progress(phase='sha256_verification')
        if partial.stat().st_size == size and sha256(partial) == expected_sha256:
            partial.replace(blob); return blob
        progress(phase='retrying_full_download_after_checksum_mismatch')
    raise ValueError('Published checkpoint SHA256 mismatch after full HTTP recovery')
