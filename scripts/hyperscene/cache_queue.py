"""Exclusive resumable claims, released automatically when a worker exits."""
import fcntl


def claim_units(out, candidates, count):
    locks=out/'locks';locks.mkdir(parents=True,exist_ok=True)
    result=[]
    for unit in candidates:
        target=out/'batches'/f'{unit:06d}.pt'
        if target.exists():continue
        f=(locks/f'{unit:06d}.lock').open('a+b')
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            f.close();continue
        if target.exists():f.close();continue
        result.append((unit,f))
        if len(result)==count:break
    return result


def release_units(claims):
    for _,f in claims:f.close()
