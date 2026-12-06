"""Sum Codex usage counters for a single turn without exporting conversation contents."""
import argparse
import json
from pathlib import Path
def usage(path,turn):
    prior={};start=None;last=None;end=None;active=False;first=None
    for line in path.open():
        item=json.loads(line)
        if item.get('type')!='event_msg':continue
        ev=item['payload'];kind=ev.get('type')
        if kind=='task_started':
            active=ev.get('turn_id')==turn
            if active:first=item['timestamp'];start=prior.copy()
        if kind=='token_count' and ev.get('info'):
            total=ev['info'].get('total_token_usage') or {}
            if active:last=total
            prior=total
        if kind=='task_complete' and active:end=item['timestamp'];break
    if start is None or last is None:raise ValueError('Turn or usage counters unavailable')
    delta={k:last[k]-start.get(k,0) for k in last}
    if any(v<0 for v in delta.values()):raise ValueError('Cumulative counters reset; inspect per-request records')
    return dict(turn=turn,started=first,ended=end,usage=delta,scope='shared chat including workflow development and operation',invoice_usd=None)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('jsonl',type=Path);p.add_argument('turn');p.add_argument('out',type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(usage(a.jsonl,a.turn),indent=2))
