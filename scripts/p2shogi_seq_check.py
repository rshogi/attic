"""Two `go`s in one session: search a position two plies earlier to depth A, then
the position itself to depth B, and compare every info line of the second go."""
import subprocess, sys, re
ATTIC, REF, EVALD, POSF = sys.argv[1:5]
DA = int(sys.argv[5]) if len(sys.argv) > 5 else 10
DB = int(sys.argv[6]) if len(sys.argv) > 6 else 8
LIMIT = int(sys.argv[7]) if len(sys.argv) > 7 else 60
positions = [l.strip() for l in open(POSF) if l.strip()][:LIMIT]


def run(exe, first, second):
    p = subprocess.Popen(['taskset', '-c', '5', exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def send(s):
        p.stdin.write(s + '\n')
        p.stdin.flush()
    send('usi')
    for o in ['EvalDir value ' + EVALD, 'BookFile value no_book', 'Threads value 1', 'USI_Hash value 256',
              'USI_OwnBook value false']:
        send('setoption name ' + o)
    send('isready')
    while p.stdout.readline().strip() != 'readyok':
        pass
    send('usinewgame')
    outs = []
    for pos, d in ((first, DA), (second, DB)):
        send('position ' + pos)
        send(f'go depth {d}')
        lines = []
        while True:
            l = p.stdout.readline()
            if l.startswith('info') and ' depth ' in l and ' nodes ' in l:
                lines.append(re.sub(r' (time|nps|hashfull) \d+', '', l.strip()))
            if l.startswith('bestmove'):
                lines.append(l.strip())
                break
        outs.append(lines)
    send('quit')
    p.wait()
    return outs


same = 0
for pos in positions:
    toks = pos.split()
    if 'moves' not in toks or len(toks) - toks.index('moves') < 4:
        continue
    first = ' '.join(toks[:-2])
    r = run(REF, first, pos)
    a = run(ATTIC, first, pos)
    ok1 = r[0] == a[0]
    ok2 = r[1] == a[1]
    same += ok1 and ok2
    if not (ok1 and ok2):
        which = 0 if not ok1 else 1
        for x, y in zip(r[which], a[which]):
            if x != y:
                print(f'DIFF go{which + 1} {pos[:70]}')
                print('  ref  ', x[:200])
                print('  attic', y[:200])
                break
        else:
            print(f'DIFF go{which + 1} length {len(r[which])} vs {len(a[which])} {pos[:70]}')
    else:
        print(f'same {pos[:70]}', flush=True)
print(f'sequences identical: {same}')
