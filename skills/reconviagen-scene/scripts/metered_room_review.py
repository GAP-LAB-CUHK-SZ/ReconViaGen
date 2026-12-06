"""Request a JSON scene patch through the same ledger as local reconstruction."""
import base64
import hashlib
import json
import os
import subprocess
import time
import urllib.request
import urllib.error
import uuid
from decimal import Decimal as D
from pathlib import Path
from room_budget import write

def _scaled_max_usd(budget, max_usd, share):
    if max_usd is not None:
        return D(str(max_usd))
    # Scale per-call ceiling proportionally with the user's room budget (limit_usd)
    return min(D('0.75'), max(D('0.15'), (budget.limit * D(str(share))).quantize(D('0.001'))))

def _scaled_min_left(budget, minimum_left, share=0.05):
    if minimum_left is not None:
        return D(str(minimum_left))
    return min(D('0.15'), max(D('0.03'), (budget.limit * D(str(share))).quantize(D('0.001'))))

def _scaled_effort(budget, reasoning_effort):
    if reasoning_effort is not None:
        return reasoning_effort
    if budget.limit <= D('0.50'):
        return 'low'
    if budget.limit >= D('3.00'):
        return 'high'
    return 'medium'

def _scaled_output_cap(budget, output_cap, default_standard=4500):
    if output_cap is not None:
        return int(output_cap)
    if budget.limit <= D('0.50'):
        return min(default_standard, 3000)
    if budget.limit >= D('2.50'):
        return max(default_standard, 7000)
    return default_standard

def _dispatch_metered(budget, stage, prompt, images, max_usd, minimum_left, output_cap=None, reasoning_effort=None, share=0.25):
    profile=budget.profile
    model=profile['model']
    endpoint=profile['endpoint'].rstrip('/')
    token=os.environ.get('ROOM_REVIEW_TOKEN') or os.environ.get('OPENAI_API_KEY')
    if token is None and profile.get('auth_command'):
        token=subprocess.check_output(profile['auth_command'],text=True).strip()
    if not token:
        raise RuntimeError('Missing API token: set ROOM_REVIEW_TOKEN or OPENAI_API_KEY, or provide auth_command in billing.json')
    headers={'Authorization':'Bearer '+token,'Content-Type':'application/json','session-id':str(uuid.uuid4())}
    content=[dict(type='input_text',text=prompt)]
    for path in images:
        content.append(dict(type='input_image',detail='high',image_url='data:image/jpeg;base64,'+
                            base64.b64encode(Path(path).read_bytes()).decode()))
    payload=[dict(role='user',content=content)]
    def post(route,data):
        req=urllib.request.Request(endpoint+route,data=json.dumps(data).encode(),headers=headers)
        with urllib.request.urlopen(req,timeout=480) as res:
            return json.load(res),res.headers
    n=None
    for tok_try in range(4):
        try:
            n=post('/responses/input_tokens',dict(model=model,input=payload))[0]['input_tokens']
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                # Non-LiteLLM OpenAI-compatible endpoints without /responses/input_tokens: safe conservative estimate
                n = max(1024, len(prompt) // 3 + 1600 * len(images))
                break
            if exc.code in (401,403,429,500,502,503,504) and tok_try<3:
                time.sleep(3*(tok_try+1))
                if exc.code in (401,403) and not (os.environ.get('ROOM_REVIEW_TOKEN') or os.environ.get('OPENAI_API_KEY')) and profile.get('auth_command'):
                    token=subprocess.check_output(profile['auth_command'],text=True).strip()
                    headers['Authorization']='Bearer '+token
                headers['session-id']=str(uuid.uuid4())
                continue
            raise
        except (urllib.error.URLError, ConnectionResetError, OSError) as exc:
            if tok_try < 3:
                time.sleep(3 * (tok_try + 1))
                headers['session-id'] = str(uuid.uuid4())
                continue
            n = max(1024, len(prompt) // 3 + 1600 * len(images))
            break
    fixed=D(n+2048)*D(profile['max_input_token_usd'])*D('1.25')+D('.01')
    eff_max=_scaled_max_usd(budget, max_usd, share)
    eff_min=_scaled_min_left(budget, minimum_left)
    eff_effort=_scaled_effort(budget, reasoning_effort)
    eff_cap=_scaled_output_cap(budget, output_cap, 4500)
    allowed=min(eff_max,budget.remaining()-eff_min)
    price=D(profile['max_output_token_usd'])
    cap=min(eff_cap,int((allowed-fixed)/price))
    if cap<400:raise ValueError('Insufficient budget for visual review and remaining renders')
    last_exc=None
    for attempt in range(5):
        rec=budget.reserve(stage if attempt==0 else f"{stage}-retry{attempt}",fixed+cap*price,source='model service',input_estimate=n,
                           output_cap=cap,model=model,reasoning_effort=eff_effort,
                           prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                           image_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in images])
        try:
            res,h=post('/responses',dict(model=model,input=payload,max_output_tokens=cap,
                                         reasoning={'effort':eff_effort},service_tier='default',store=False))
            break
        except urllib.error.HTTPError as exc:
            last_exc=exc
            if exc.code in (400,401,403,404,422,429,500,502,503,504):
                budget.settle(rec,D('0'),'rejected',http_status=exc.code)
            if exc.code in (401,403,429,500,502,503,504) and attempt<4:
                time.sleep(4*(attempt+1))
                # Refresh auth token & rotate session-id on 401/403
                if exc.code in (401,403) and os.environ.get('ROOM_REVIEW_TOKEN') is None:
                    token=subprocess.check_output(profile['auth_command'],text=True).strip()
                    headers['Authorization']='Bearer '+token
                headers['session-id']=str(uuid.uuid4())
                continue
            raise
        except (urllib.error.URLError, ConnectionResetError, OSError) as exc:
            last_exc = exc
            budget.settle(rec, D('0'), 'network_error', error=str(exc)[:200])
            if attempt < 4:
                time.sleep(4 * (attempt + 1))
                headers['session-id'] = str(uuid.uuid4())
                continue
            raise
    else:
        raise last_exc
    cost=h.get('x-litellm-response-cost')
    if cost is not None:
        settled_cost = D(cost)
    else:
        u = res.get('usage') or {}
        in_tok = D(str(u.get('input_tokens', n)))
        out_tok = D(str(u.get('output_tokens', 0)))
        settled_cost = (in_tok * D(profile['max_input_token_usd']) + out_tok * D(profile['max_output_token_usd'])).quantize(D('0.000001'))
    budget.settle(rec,settled_cost,res['status'],usage=res['usage'],
                  response_id=res['id'],served_model=res['model'],tier=res.get('service_tier'))
    if profile.get('strict_model_match', False):
        if res['model']!=model or res.get('service_tier')!='default':raise RuntimeError('Unexpected service model/tier')
    else:
        if not str(res.get('model','')).startswith(model) or res.get('service_tier') not in (None, 'default'):
            raise RuntimeError(f"Unexpected service model/tier: {res.get('model')} / {res.get('service_tier')}")
    raw='\n'.join(c['text'] for item in res['output'] if item['type']=='message'
                  for c in item['content'] if c['type']=='output_text')
    (budget.room/(stage+'-response.txt')).write_text(raw)
    if res['status']!='completed':raise RuntimeError('Review response incomplete; retain its receipt')
    return raw

def review(budget, stage, prompt, images, max_usd=None, minimum_left=None, output_cap=None, reasoning_effort=None):
    raw=_dispatch_metered(budget, stage, prompt, images, max_usd, minimum_left,
                          output_cap=output_cap, reasoning_effort=reasoning_effort, share=0.25)
    return json.loads(raw[raw.index('{'):raw.rindex('}')+1])

def author_code(budget, stage, prompt, images, max_usd=None, minimum_left=None, output_cap=None, reasoning_effort=None):
    """Metered Astra call for editable Blender-Python shell, large-object, or code-level visual repair."""
    return _dispatch_metered(budget, stage, prompt, images, max_usd, minimum_left,
                             output_cap=output_cap if output_cap is not None else _scaled_output_cap(budget, None, 5000),
                             reasoning_effort=reasoning_effort, share=0.30)
