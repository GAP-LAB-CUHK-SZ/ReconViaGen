"""Verify that the exported room descends only from accepted, receipted patches."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(room,release):
    profile=load(room/'billing.json')
    records=[load(p) for p in (room/'ledger').glob('*.json')]
    include_local=bool(profile.get('include_local_in_limit', False))
    api_usd=sum((Decimal(str(r.get('usd',r['reservation_usd']))) for r in records if r.get('source') in ('model service','prior run mixed cost')),Decimal(0))
    local_usd=sum((Decimal(str(r.get('usd',r['reservation_usd']))) for r in records if r.get('source') not in ('model service','prior run mixed cost')),Decimal(0))
    billed_total=(api_usd+local_usd) if include_local else api_usd
    assert billed_total<=Decimal(str(profile['limit_usd'])), f'Total billed spend {billed_total} (api={api_usd}, local={local_usd}) exceeds limit {profile["limit_usd"]}'
    review=load(room/'review-result.json')
    assert len(review['rounds'])>=1
    selected=sha(room/'base.blend');trace=[]
    for n,decision in enumerate(review['rounds'],1):
        step=room/f'round-{n}'
        receipt=[r for r in records if r['stage']==f'review-{n}' and r['status']=='completed']
        assert receipt and 'response_id' in receipt[-1]
        raw=(room/f'review-{n}-response.txt').read_text()
        patch=json.loads(raw[raw.index('{'):raw.rindex('}')+1]);patch['round']=n
        assert patch==load(step/'patch.json')==decision['patch']
        assert decision==load(step/'decision.json') and decision['input_sha256']==selected
        candidate=sha(step/'scene.blend')
        assert candidate==decision['candidate_sha256']
        if decision['accepted']:selected=candidate
        trace.append(dict(round=n,patch_matches_provider=True,accepted=decision['accepted'],
                          before_board_sha256=sha(step/'before.jpg'),after_board_sha256=sha(step/'after.jpg')))
    assert selected==sha(release)==review['sha256']
    return dict(verified=True,sha256=selected,billing_scope='api_plus_local' if include_local else 'api_only',
                api_usd=str(api_usd),local_usd=str(local_usd),billed_total_usd=str(billed_total),rounds=trace)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('room',type=Path);parser.add_argument('release',type=Path)
    args=parser.parse_args();print(json.dumps(verify(args.room,args.release),indent=2))
