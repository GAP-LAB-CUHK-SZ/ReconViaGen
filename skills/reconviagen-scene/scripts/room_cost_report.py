"""Reconcile execution receipts and expose unpriced work in the delivery manifest."""
import json
from decimal import Decimal as D
from pathlib import Path

def report(room, shared_usage=None):
    profile=json.loads((room/'billing.json').read_text())
    rows=[json.loads(p.read_text()) for p in sorted((room/'ledger').glob('*.json'))]
    service=[r for r in rows if r.get('source')=='model service']
    prior=[r for r in rows if r.get('source')=='prior run mixed cost']
    compute=[r for r in rows if r.get('source') not in ('model service','prior run mixed cost')]
    settled=lambda items:sum((D(r['usd']) for r in items if 'usd' in r),D(0))
    include_local=bool(profile.get('include_local_in_limit', False))
    counted=rows if include_local else (service+prior)
    holds=sum((D(r['reservation_usd']) for r in counted if 'usd' not in r),D(0))
    api_usd=settled(service); prior_usd=settled(prior); local_usd=settled(compute)
    limit=D(str(profile['limit_usd']))
    billed_total=(api_usd+prior_usd+local_usd) if include_local else (api_usd+prior_usd)
    local_gpu_s=sum(float(r.get('elapsed_seconds',0.0)) for r in compute if r.get('gpu'))
    local_cpu_s=sum(float(r.get('elapsed_seconds',r.get('cpu_seconds',0.0))) for r in compute if not r.get('gpu'))
    mask=[]
    for f in sorted(room.glob('mask-*.time')):
        timing=[float(x) for x in f.read_text().split()]
        if len(timing)!=3:raise ValueError(f'Incomplete mask timing {f}')
        wall,user,system=timing
        gpu=f.name.startswith('mask-sam')
        mask.append(dict(phase=f.stem,wall_seconds=wall,cpu_user_seconds=user,
                         cpu_system_seconds=system,gpu=gpu))
    return dict(scene=room.name,limit_usd=str(limit),billing_scope='api_only' if not include_local else 'api_plus_local',
                api_receipts_usd=str(api_usd),prior_mixed_cost_usd=str(prior_usd),
                unsettled_held_usd=str(holds),charged_or_reserved_usd=str(billed_total+holds),
                remaining_api_usd=str(limit-(billed_total+holds)),
                within_operational_allowance=(billed_total+holds)<=limit,
                local_compute_separate=dict(gpu_wall_seconds=round(local_gpu_s,2),cpu_wall_seconds=round(local_cpu_s,2),
                                            estimated_usd=str(local_usd),
                                            note='Local GPU/CPU tracked as wall time; excluded from $1 API cap by default'),
                mask_separate=mask,shared_session=shared_usage,
                events=sorted(rows,key=lambda r:r['started']))
