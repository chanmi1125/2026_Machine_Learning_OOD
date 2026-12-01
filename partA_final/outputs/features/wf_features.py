import numpy as np


def apply_window(t, d, skip_k=0, max_time=None):
    t = np.asarray(t, dtype=np.float64)
    d = np.asarray(d, dtype=np.int8)
    if max_time is not None:
        keep = t <= max_time
        t, d = t[keep], d[keep]
    if skip_k:
        t, d = t[skip_k:], d[skip_k:]
    if len(t):
        t = t - t[0]
    return t, d


def bursts(d):
    if len(d) == 0:
        return np.zeros(0, dtype=np.int32)
    starts = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
    lengths = np.diff(np.r_[starts, len(d)])
    return (lengths * d[starts]).astype(np.int32)


def _safe(f, x, default=0.0):
    return float(f(x)) if len(x) else default


WINDOW = 30
CHUNK = 20

STAT_GROUPS = {
    'volume':        ['n_total', 'n_in', 'n_out'],
    'ratio':         ['in_ratio', 'out_ratio'],
    'window':        [f'first{WINDOW}_in', f'first{WINDOW}_out', f'last{WINDOW}_in', f'last{WINDOW}_out'],
    'concentration': [f'out_conc_{s}' for s in ['mean', 'std', 'min', 'max', 'median']],
    'trans_time':    [f'tt_{w}_{q}' for w in ['all', 'in', 'out'] for q in [25, 50, 75, 100]],
    'iat':           [f'iat_{w}_{s}' for w in ['all', 'in', 'out'] for s in ['zero_ratio', 'max', 'mean', 'std', 'q75']],
    'pps':           [f'pps_{s}' for s in ['mean', 'std', 'min', 'max', 'median']],
    'ordering':      ['order_out_mean', 'order_out_std', 'order_in_mean', 'order_in_std'],
    'burst_stats':   [f'burst_{w}_{s}' for w in ['in', 'out'] for s in ['count', 'mean', 'std', 'max']],
}
STAT_NAMES = [n for g in STAT_GROUPS.values() for n in g]


def stat_features(t, d):
    n = len(d)
    is_out = d == 1
    n_out = int(is_out.sum())
    n_in = n - n_out
    f = [n, n_in, n_out,
         n_in / n if n else 0.0, n_out / n if n else 0.0]

    first, last = d[:WINDOW], d[-WINDOW:] if n else d
    f += [int((first == -1).sum()), int((first == 1).sum()), int((last == -1).sum()), int((last == 1).sum())]

    conc = np.add.reduceat(is_out.astype(np.int32), np.arange(0, n, CHUNK)) if n else np.zeros(0)
    f += [_safe(np.mean, conc), _safe(np.std, conc), _safe(np.min, conc), _safe(np.max, conc), _safe(np.median, conc)]

    for sel in [slice(None), d == -1, is_out]:
        ts = t[sel]
        f += list(np.percentile(ts, [25, 50, 75, 100])) if len(ts) else [0.0] * 4

    for sel in [slice(None), d == -1, is_out]:
        iat = np.diff(t[sel])
        nz = iat[iat > 0]
        f += [float(np.mean(iat == 0)) if len(iat) else 0.0,
              _safe(np.max, nz), _safe(np.mean, nz), _safe(np.std, nz),
              float(np.percentile(nz, 75)) if len(nz) else 0.0]

    pps = np.bincount(np.floor(t).astype(np.int64)) if n else np.zeros(0)
    f += [_safe(np.mean, pps), _safe(np.std, pps), _safe(np.min, pps), _safe(np.max, pps), _safe(np.median, pps)]

    pos = np.arange(n)
    pos_out, pos_in = pos[is_out], pos[~is_out]
    f += [_safe(np.mean, pos_out), _safe(np.std, pos_out), _safe(np.mean, pos_in), _safe(np.std, pos_in)]

    b = bursts(d)
    bursts_in, bursts_out = -b[b < 0], b[b > 0]
    for x in (bursts_in, bursts_out):
        f += [len(x), _safe(np.mean, x), _safe(np.std, x), _safe(np.max, x)]
    return np.asarray(f, dtype=np.float32)


N_DIR = 500
N_BURST = 100
N_CUMUL = 100


def seq_names(n_dir=N_DIR, n_burst=N_BURST, n_cumul=N_CUMUL):
    return ([f'dir_{i}' for i in range(n_dir)] + [f'burst_{i}' for i in range(n_burst)]
            + [f'cumul_{i}' for i in range(n_cumul)])


def seq_features(t, d, n_dir=N_DIR, n_burst=N_BURST, n_cumul=N_CUMUL):
    dir_seq = np.zeros(n_dir, dtype=np.float32)
    dd = d[:n_dir]
    dir_seq[:len(dd)] = dd

    b = bursts(d)[:n_burst]
    burst_seq = np.zeros(n_burst, dtype=np.float32)
    burst_seq[:len(b)] = b

    if len(d) >= 2:
        c = np.cumsum(d)
        cumul = np.interp(np.linspace(0, len(c) - 1, n_cumul), np.arange(len(c)), c).astype(np.float32)
    else:
        cumul = np.full(n_cumul, float(d.sum()) if len(d) else 0.0, dtype=np.float32)
    return np.concatenate([dir_seq, burst_seq, cumul])


def single_seq(t, d, kind, n):
    if kind == 'dir':
        return seq_features(t, d, n, 0, 0)[:n]
    if kind == 'burst':
        return seq_features(t, d, 0, n, 0)[:n]
    if kind == 'cumul':
        return seq_features(t, d, 0, 0, n)[-n:]
    raise ValueError(kind)


def extract_seq(times, dirs, kind, n, skip_k=0, max_time=None):
    return np.vstack([single_seq(*apply_window(t, d, skip_k, max_time), kind, n) for t, d in zip(times, dirs)])


SEQ_GROUPS = {'dir_seq': N_DIR, 'burst_seq': N_BURST, 'cumul': N_CUMUL}


def group_slices():
    out, i = {}, 0
    for g, names in STAT_GROUPS.items():
        out[g] = slice(i, i + len(names))
        i += len(names)
    for g, n in SEQ_GROUPS.items():
        out[g] = slice(i, i + n)
        i += n
    return out


def name_to_group():
    names = feature_names()
    return {names[j]: g for g, s in group_slices().items() for j in range(s.start, s.stop)}


def feature_names(kind='combined'):
    return {'stat': STAT_NAMES, 'seq': seq_names(), 'combined': STAT_NAMES + seq_names()}[kind]


def extract_all(times, dirs, skip_k=0, max_time=None, kind='combined'):
    rows = []
    for t, d in zip(times, dirs):
        tw, dw = apply_window(t, d, skip_k, max_time)
        parts = []
        if kind in ('stat', 'combined'):
            parts.append(stat_features(tw, dw))
        if kind in ('seq', 'combined'):
            parts.append(seq_features(tw, dw))
        rows.append(np.concatenate(parts))
    return np.vstack(rows)
