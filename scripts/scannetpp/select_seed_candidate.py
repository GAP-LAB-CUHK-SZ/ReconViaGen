"""Generate and rank ScanNet++ object seeds, then fit/export an independent mesh."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib import request

SCRIPTS=Path(__file__).resolve().parent
PILOT=SCRIPTS.parents[1]/'outputs/scannetpp_small_dense_pilots'
REVISION=PILOT/'instance_revision'
TOOLS=REVISION/'seed_selection'
FIT=REVISION/'furniture/run.sh'
VL_PY=Path('/root/miniconda3/envs/qwen3_vl/bin/python')
DEFAULT_VLM='Qwen/Qwen3-VL-30B-A3B-Instruct'

def read(path):
    return json.loads(path.read_text())

def write(path,data):
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n');tmp.replace(path)

def command(args,env=None):
    subprocess.run(list(map(str,args)),check=True,env=env)

@contextlib.contextmanager
def vision_server(args,env,root):
    if args.vlm_url:
        yield args.vlm_url
        return
    model_dir=args.model_dir
    if model_dir is None:
        cache=Path(os.environ.get('HF_HUB_CACHE',str(Path.home()/'.cache/huggingface/hub')))/('models--'+DEFAULT_VLM.replace('/','--'))
        model_dir=cache/'snapshots'/(cache/'refs/main').read_text().strip()
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    address=f'http://127.0.0.1:{port}'
    with (root/'semantic-server.log').open('a') as logfile:
        # The pose and vision interpreters ship incompatible cuDNN libraries.
        prefix = args.vl_python.absolute().parents[1]
        vision_libs = sorted(prefix.glob('lib/python*/site-packages/nvidia/*/lib'))
        vision_env = {**env, 'CONDA_PREFIX': str(prefix), 'LD_LIBRARY_PATH': os.pathsep.join(
            [*map(str, vision_libs), str(prefix / 'lib'), env.get('LD_LIBRARY_PATH', '')])}
        proc=subprocess.Popen([str(args.vl_python),str(TOOLS/'semantics/serve_local.py'),'--model-dir',str(model_dir),'--port',str(port)],env=vision_env,stdout=logfile,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError(f'Vision server exited; see {logfile.name}')
                try:
                    with request.urlopen(address+'/health',timeout=1) as response:
                        if response.status==200:break
                except OSError:pass
                time.sleep(1)
            else:raise TimeoutError(f'Vision server startup timed out; see {logfile.name}')
            yield address+'/v1'
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=12)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest',type=Path,help='Resume from a completed generation manifest')
    source.add_argument('--tag',help='Generate for a prepared scene_instance, e.g. e3e0617f98_0053')
    parser.add_argument('--view',help='Training DSLR camera for generation')
    parser.add_argument('--mask',nargs=2,action='append',metavar=('LABEL','SOURCE'),help='Forwarded to the generator: raw, clean, or an image path')
    parser.add_argument('--reference',nargs=2,action='append',default=[],metavar=('LABEL','DIR'),help='Import a previous generation directory')
    parser.add_argument('--seeds',nargs='+',type=int,default=[7,17,42,73,101,137,211,313])
    parser.add_argument('--output',type=Path,help='New or resumable generation directory')
    parser.add_argument('--gpus',default='0',help='Generation GPU indices; ranking and baking use the first')
    parser.add_argument('--reference-id',help='Rank different meshes against this approved candidate ID, excluding its original geometry')
    parser.add_argument('--description',help='Target appearance and relation for the blind visual judge')
    parser.add_argument('--model-dir',type=Path,help='Local Qwen3-VL-30B-A3B-Instruct checkpoint for unreferenced ranking')
    parser.add_argument('--vlm-url',help='Use an already running local Qwen vision endpoint')
    parser.add_argument('--vl-python',type=Path,default=VL_PY,help='Interpreter with PyTorch and Transformers')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--rank-only',action='store_true',help='Write ranking and candidate panels without baking the automatic winner')
    args=parser.parse_args()
    if not (args.description or args.reference_id):parser.error('Supply a target description or an approved reference ID.')
    if args.workers<1:parser.error('--workers must be positive')
    if args.manifest:
        manifest=args.manifest.resolve()
    else:
        if not args.view:parser.error('--view is required when generating')
        root=(args.output or TOOLS/args.tag).resolve()
        gen=[sys.executable,SCRIPTS/'generate_seed_candidates.py','--tag',args.tag,'--view',args.view,'--output',root,'--seeds',*args.seeds,'--gpus',args.gpus]
        for label,mask in args.mask or [('clean','clean')]:gen+=['--mask',label,{'raw':'mask','clean':'photo_mask'}.get(mask,mask)]
        for label,directory in args.reference:gen+=['--reference',label,directory]
        command(gen);manifest=root/'manifest.json'
    root=manifest.parent/'ranking';root.mkdir(exist_ok=True)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':args.gpus.split(',')[0],'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'}
    command([FIT,TOOLS/'prepare_ranking.py','--manifest',manifest,'--description',args.description or 'Match the approved multi-view mesh.','--workers',args.workers],env)
    output=root/('reference-scores.json' if args.reference_id else 'semantic-selection.json')
    if args.reference_id:
        command([args.vl_python,SCRIPTS/'rank_seed_exemplars.py','--geometry',root/'geometry.json','--reference-id',args.reference_id,'--output',output],env)
    else:
        scores=root/'semantic-scores.json'
        with vision_server(args,env,root) as url:
            command([sys.executable,TOOLS/'semantics/score_semantics.py','--manifest',root/'semantic-input.json','--output',scores,'--base-url',url])
        result=read(scores);rows={r['id']:r for r in read(root/'geometry.json')['candidates']}
        good=lambda r:r['iou']>=max(.35,max(x['iou'] for x in rows.values())-.16) and r['depth_m']<=max(.025,2.5*min(x['depth_m'] for x in rows.values()))
        eligible=[k for k in result['ranking'] if good(rows[k]) and result['recognizable'][k]]
        preferred=result['winner']; selected=preferred if preferred in eligible else None
        write(output,dict(mode='blind_multiview',selected=selected,shortlist=eligible[:3],needs_review=selected is None,semantic_scores=scores.name,
                          semantic_sha256=hashlib.sha256(scores.read_bytes()).hexdigest()))
    selected=read(output)['selected']
    print(f'Selection: {output}; candidate: {selected or "needs review"}',flush=True)
    if selected and not args.rank_only:
        dest=manifest.parent/('auto-reference' if args.reference_id else 'auto-blind')
        command([FIT,TOOLS/'finalize_candidate.py','--manifest',manifest,'--selection',output,'--out',dest],env)
        print(f'Asset: {dest}',flush=True)
if __name__=='__main__':main()
