"""Resume the pinned YOLO26n-seg release. Validate before loading any checkpoint."""
import hashlib
from pathlib import Path
import subprocess
import time

DEST = Path('artifacts/v44a/yolo26n-seg.pt')
SIZE = 6719965
SHA = '361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f'
SOURCES = ['https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt',
           'https://api.github.com/repos/ultralytics/assets/releases/assets/340096328']


def verified(path):
    return path.is_file() and path.stat().st_size == SIZE and hashlib.sha256(path.read_bytes()).hexdigest() == SHA


def fetch(dest=DEST, runner=subprocess.run, wait=time.sleep):
    if dest.exists():
        if not verified(dest):
            raise ValueError('Existing weights failed verification. Preserved unchanged.')
        print('Existing weights verified')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix('.pt.download')
    for attempt in range(13):
        n = part.stat().st_size if part.exists() else 0
        print(f'Cached {n:,}/{SIZE:,} bytes ({100*n/SIZE:.1f}%)', flush=True)
        if n >= SIZE:
            if verified(part):
                part.rename(dest)
                print('SHA-256 OK')
                return
            backup = part.with_name(part.name+'.bad-'+str(time.time_ns()))
            part.rename(backup)
            print('Failed checksum, preserved as', backup)
            n = 0
        if attempt == 12:
            raise SystemExit('Download paused. Rerun the same command to resume.')
        cmd = ['curl.exe','--fail','--location','--proto','=https','--proto-redir','=https',
               '--connect-timeout','45','--speed-limit','100','--speed-time','90',
               '--header','Accept: application/octet-stream','--output',str(part)]
        if n:
            cmd.extend(['--continue-at','-'])
        proc = runner(cmd+[SOURCES[attempt%2]])
        if proc.returncode:
            print('Transfer interrupted. Rechecking local offset.',flush=True)
            wait(min(3+attempt,10))


if __name__=='__main__':
    fetch()
