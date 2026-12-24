import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
HOME = ROOT.parent
KV = HOME / 'vllm_kv_20261215'
PREVIOUS = KV / 'round1'
VENV = HOME / '三项目实验_20261213/vllm_env'
PYTHON = VENV / 'bin/python'
sys.path.insert(0, str(HOME / 'labram_serving_gemm_20261209_retry1/code'))
from common import environment, now, save, sha, snapshot


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def payloads():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(HOME / 'ai_infra_projects/models/Qwen3-8B-b968826d/tokenizer.json'))
    source = PREVIOUS / 'inputs.json'
    assert sha(source) == read(PREVIOUS / 'reference/protocol.json')['inputs']
    results = {}
    for key, ids in read(source).items():
        text = tokenizer.decode(ids, skip_special_tokens=False)
        encoded = tokenizer.encode(text, add_special_tokens=False).ids
        results[key] = dict(text=text, ids=encoded, changed=ids != encoded)
    return results
