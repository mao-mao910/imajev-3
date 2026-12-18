"""Deployment paths. Models stay outside the application and are read-only."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('EMWEB_DATA', ROOT / 'webapp_data')).resolve()
DB_PATH = DATA / 'app.sqlite3'
EM_ROOT = Path(os.environ.get('EMWEB_EM_ROOT', '/data1/public_zone/project/EMproposal'))
JEV_ROOT = Path(os.environ.get('EMWEB_JEV_ROOT', EM_ROOT / 'code/yuxuan/imajev'))
ENVS = Path('/data/wuhongjun/software/miniconda3/envs')
WEB_ENV_PYTHON = ROOT / '.venv-web/bin/python'
WEB_PYTHON = os.environ.get('EMWEB_PYTHON', str(WEB_ENV_PYTHON if WEB_ENV_PYTHON.is_file() else ENVS / 'roi_annot/bin/python'))
JEV_KERNEL_PYTHON = ROOT / '.venv-jev-kernels/bin/python'
JEV_PYTHON = os.environ.get('EMWEB_JEV_PYTHON', str(JEV_KERNEL_PYTHON if JEV_KERNEL_PYTHON.is_file() else JEV_ROOT / '.venv/bin/python'))
MODEL_PYTHONS = {'sam': str(ENVS / 'emagent/bin/python'), 'pfrpn': str(ENVS / 'pfrpn/bin/python'),
                 'vlm': str(ENVS / 'emagent/bin/python'), 'jev': JEV_PYTHON}
CHECKPOINTS = Path(os.environ.get('EMWEB_CHECKPOINTS', '/data/wuhongjun/project/SegAgent/checkpoints/em_viewagent'))
DEVICE = os.environ.get('EMWEB_DEVICE', 'cuda:1')
COOKIE = 'emweb_session'

def prepare_dirs():
    DATA.mkdir(parents=True,exist_ok=True)
    if os.name=='posix': DATA.chmod(0o700)
    for name in ('previews', 'logs', 'exports', 'cache', 'run'):
        (DATA / name).mkdir(parents=True, exist_ok=True)
