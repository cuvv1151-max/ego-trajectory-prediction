"""Interactive local uploader. Use only with a user-selected private GPU."""
import argparse
import hashlib
from pathlib import Path
import re
import shlex
import subprocess
from v5.prepare57 import OUT


def remote_script(remote, digest, modelscope=False):
    extra = " modelscope" if modelscope else ""
    run = """echo 'Downloading Qwen/Qwen3-VL-2B-Instruct via ModelScope'
env/bin/python -u -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-VL-2B-Instruct', local_dir='./models/Qwen3-VL-2B-Instruct')"
echo 'Model download finished. Starting local inference.'
HF_HUB_OFFLINE=1 env/bin/python -u ground57.py --model ./models/Qwen3-VL-2B-Instruct""" if modelscope else "env/bin/python -u ground57.py"
    return f"""set -e
export PATH=/root/miniconda3/bin:$PATH
echo '{digest}  {remote}.zip' | sha256sum -c -
mkdir -p {remote}
cd {remote}
python -m zipfile -e {remote}.zip .
python ground57.py --check
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
if [ ! -x env/bin/python ]; then python -m venv --system-site-packages env; fi
env/bin/python -V
env/bin/python -m pip --version
env/bin/python -c "import sys; sys.exit('Use a newer GPU image with Python 3.11 or 3.12') if sys.version_info < (3,9) else None"
ready=0
for index in https://mirrors.aliyun.com/pypi/simple/ https://pypi.tuna.tsinghua.edu.cn/simple/ https://pypi.org/simple/; do
    echo "Checking dependencies via $index"
    if PIP_CONFIG_FILE=/dev/null env/bin/python -m pip --isolated --disable-pip-version-check install --index-url "$index" --timeout 25 --retries 1 'transformers>=4.57,<5' pillow{extra}; then
        ready=1
        break
    fi
done
if [ "$ready" != 1 ]; then
    echo "All three package indexes failed. Check the Python version and pip output above."
    exit 2
fi
env/bin/python -c "import transformers; print('Transformers',transformers.__version__); from transformers import AutoProcessor, Qwen3VLForConditionalGeneration"
echo 'Starting Qwen3-VL model loading and inference'
{run}
test -s results57.zip"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument('host',help='root@hostname')
    p.add_argument('port',type=int)
    p.add_argument('--resume',action='store_true',help='Verify and reuse the remote archive')
    p.add_argument('--modelscope',action='store_true',help='Download Qwen weights via ModelScope and load offline')
    a = p.parse_args()
    if not re.fullmatch(r'root@[a-zA-Z0-9][a-zA-Z0-9.-]*',a.host) or not 1<=a.port<=65535:
        p.error('Expected root@hostname and SSH port')
    src = OUT/'v57_gpu.zip'
    dst = OUT/'results57.zip'
    if dst.exists():
        raise FileExistsError(dst)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    remote = '/root/v57_'+digest[:16]
    scp = ['scp','-P',str(a.port)]
    ssh = ['ssh','-p',str(a.port),a.host]
    if a.resume:
        print('Reusing remote archive on',a.host,remote,flush=True)
    else:
        print('Uploading private image kit to',a.host,remote,flush=True)
        subprocess.run(scp+[str(src),a.host+':'+remote+'.zip'],check=True)
    rc = subprocess.run(ssh+['bash -lc '+shlex.quote(remote_script(remote,digest,a.modelscope))]).returncode
    if rc:
        raise SystemExit(f'Remote run stopped (exit {rc}). See the error above.')
    tmp = dst.with_suffix('.part')
    subprocess.run(scp+[a.host+':'+remote+'/results57.zip',str(tmp)],check=True)
    from v5.fusion57 import read_predictions
    import json
    read_predictions(tmp,json.loads((OUT/'pilot/tasks.json').read_text()))
    tmp.replace(dst)
    print('Verified 72 records',dst)


if __name__=='__main__':
    main()
