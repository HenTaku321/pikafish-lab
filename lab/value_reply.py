"""Bounded inner reply verification. Trace only, never replaces a score or a move."""
FIELDS = ('active','saved','tested','alternate','raised','nodes')


def proof(lines):
    matches = [s.split()[3:] for s in lines if s.startswith('info string lab-reply ')]
    if len(matches)!=1 or len(matches[0])!=len(FIELDS):
        raise ValueError('Missing or duplicate reply trace')
    trace = {}
    for name,item in zip(FIELDS,matches[0],strict=True):
        key,sep,value = item.partition('=')
        if key!=name or not sep or not value.isascii() or not value.isdigit():
            raise ValueError('Malformed reply trace')
        trace[name] = int(value)
    return trace


def verify(trace,line,active):
    if (set(trace)!=set(FIELDS) or any(type(v) is not int or v<0 for v in trace.values())
            or trace['active']!=int(active) or trace['saved']>8 or trace['tested']>2
            or trace['raised']>trace['tested'] or trace['alternate']>trace['tested']
            or trace['nodes']>max(p['n'] for p in line['pv']) or trace['nodes']<trace['tested']
            or (not active and any(trace.values())) or (trace['tested'] and
                (not trace['saved'] or line['dep']!=17 or line['multi']!=2 or len(line['pv'])!=2))
            or (not trace['tested'] and trace['nodes'])):
        raise ValueError('Invalid reply verification evidence')
