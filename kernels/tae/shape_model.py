#!/usr/bin/env python3
"""Field model for the TAE si8 matmul shape sweep (Round 2).

This module makes the rules decoded in docs/tae_acu_ir.md §10 executable.
It is deliberately a *field* model, not a full image generator yet:

  * quantInfo: channels = N, q = [0, s*s, 1, 0]
  * the four K-phase TAE groups (for M=N=64, K a multiple of 128 >= 128)
  * the final MAC group's (f2, f3, f5) as a function of (M, N)
  * the number of MAC groups (mac_pairs)

The per-shape instruction schedule, local SRAM addresses (f1/f4/f6),
VPU 67f8/67fc addresses and the low-region codegen class are still taken
from the structured shape table / schedule template; see §10.

shape_table.json is derived metadata from dev-time oracle captures.  It
contains no capture bytes.  Run `--self-test` to check the rules against
all 29 entries.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, 'shape_table.json')

# Final MAC (TAE group end-imm 0x12400003): f3/f5 depend only on N.
# tuple is (f3, f5); f2 is looked up in MAC_F2_BY_MN.
MACS_BY_N = {
    32:  (0x00010000, 0x00010020),
    48:  (0x00020001, 0x00030001),
    64:  (0x00020001, 0x00040001),
    96:  (0x00030001, 0x00060001),
    128: (0x00040000, 0x00080001),
    256: (0x00080001, 0x00100001),
}

# Final MAC f2 as a function of the output tile (M, N).  The high 16 bits
# track the tiled M dimension (M_tile-1); the low bits encode the output
# tile mode/count.  Observed over the 29-shape sweep; not a closed formula.
MAC_F2_BY_MN = {
    (32, 32):  0x001f0001,
    (32, 64):  0x001f0003,
    (48, 64):  0x002f0003,
    (64, 32):  0x003f0001,
    (64, 48):  0x003f0002,
    (64, 64):  0x003f0003,
    (64, 96):  0x003f0005,
    (64, 128): 0x00ff0001,
    (64, 256): 0x007f0003,
    (96, 64):  0x005f0003,
    (128, 64): 0x007f0003,
    (128, 128): 0x00ff0001,
    (128, 256): 0x007f0003,
    (256, 64): 0x007f0003,
    (256, 128): 0x01ff0001,
}

# Number of 4-engine MAC groups (each pair is two TAE groups: pre-MAC +
# MAC).  Observed tiling choice, asymmetric in M/N; not ceil(M*N/8192).
MAC_PAIRS_BY_MN = {
    (32, 32): 1, (32, 64): 1, (48, 64): 1, (64, 32): 1, (64, 48): 1,
    (64, 64): 1, (64, 96): 1, (64, 128): 1, (64, 256): 2,
    (96, 64): 1, (128, 64): 1, (128, 128): 2, (128, 256): 4,
    (256, 64): 2, (256, 128): 2,
}

# K-phase group end-imm 0x00400003: observed for K=128..768 (multiples of 128).
# (f2, f3, f5); the K=192 schedule is different and not modelled here.
KPHASE_004 = {
    128: (0x0007000f, 0x00010002, 0x00000001),
    256: (0x000f000f, 0x00010004, 0x00010002),
    384: (0x0017000f, 0x00010006, 0x00010003),
    512: (0x0007003f, 0x00010008, 0x00000004),
    640: (0x0027000f, 0x0001000a, 0x00010005),
    768: (0x002f000f, 0x0001000c, 0x00010006),
}


def quantinfo(M, N, K, scale=0.01):
    """Return the fields of the .rodata quantInfo table."""
    return {'channels': N, 'q': [0.0, scale * scale, 1.0, 0.0]}


def k_phase_fields(K):
    """Return the four K-phase TAE group fields for M=N=64.

    Applies to K >= 128, K % 128 == 0.  Returns a dict mapping
    end-imm -> (f2, f3, f5), or None if unsupported.
    """
    if K < 128 or K % 128:
        return None
    k8, k4, k64 = K // 8, K // 4, K // 64
    return {
        0x01500003: (0x00070000 | (k8 - 1), (k8 << 16) | 1, 1),
        0x30400003: (((k4 - 1) << 16) | 3, 0x00010000 | k4, 0x00010000 | k8),
        0x00400003: KPHASE_004.get(K),
        0x00600003: (((k8 - 1) << 16) | 7, 0x00010000, 0x00010000 | k64),
    }


def final_mac_fields(M, N):
    """Return (f2, f3, f5) of the final MAC group for an observed (M, N)."""
    if N not in MACS_BY_N or (M, N) not in MAC_F2_BY_MN:
        return None
    f3, f5 = MACS_BY_N[N]
    # N=32 is the one case where f5 also depends on M (32x32 vs 64x32).
    if N == 32 and M == 32:
        f5 = 0x00010010
    return MAC_F2_BY_MN[(M, N)], f3, f5


def mac_pairs(M, N):
    return MAC_PAIRS_BY_MN.get((M, N))


def load_table(path=TABLE):
    with open(path) as f:
        return json.load(f)['shapes']


def _tuple_from_hex(s):
    return tuple(int(x, 16) for x in s.split(','))


def self_test(path=TABLE):
    shapes = load_table(path)
    errors = []
    checked = 0
    for s in shapes:
        M, N, K = s['M'], s['N'], s['K']
        scale = s.get('scale', 0.01)
        q = quantinfo(M, N, K, scale)
        if s['channels'] != q['channels']:
            errors.append('%s: channels %d != N %d' % (s['name'], s['channels'], N))
        if s['rodata_bytes'] != s['const_pre_bytes'] + N * 16 + s['const_post_bytes']:
            errors.append('%s: rodata size != pre+quant+post' % s['name'])
        if abs(q['q'][1] - 1e-4) > 1e-12:
            errors.append('%s: unexpected q[1]' % s['name'])
        checked += 3
        pred = final_mac_fields(M, N)
        obs = {_tuple_from_hex(x) for x in s['mac_fields']}
        tail = _tuple_from_hex(s['tail_mac_fields'])
        if pred is not None:
            checked += 1
            if pred != tail:
                errors.append('%s: MAC pred %s != tail %s' % (s['name'], pred, tail))
        pp = mac_pairs(M, N)
        if pp is not None:
            checked += 1
            if pp != s['mac_pairs']:
                errors.append('%s: mac_pairs %d != %d' % (s['name'], pp, s['mac_pairs']))
        kp = s.get('kphase_fields')
        if kp is not None:
            predk = k_phase_fields(K)
            for end, key in ((0x01500003, '01500003'), (0x30400003, '30400003'),
                             (0x00400003, '00400003'), (0x00600003, '00600003')):
                if key not in kp:
                    continue
                checked += 1
                want = _tuple_from_hex(kp[key])
                got = predk[end] if predk else None
                if got != want:
                    errors.append('%s: K-phase %s pred %s != obs %s'
                                  % (s['name'], key, got, want))
    print('self-test: %d checks across %d shapes, %d errors'
          % (checked, len(shapes), len(errors)))
    for e in errors[:20]:
        print('  FAIL', e)
    return 1 if errors else 0


def report(M, N, K, scale=0.01):
    print('shape (%d, %d, %d) scale=%g' % (M, N, K, scale))
    print('  quantinfo: channels=%d q=%s' % (N, quantinfo(M, N, K, scale)['q']))
    print('  final MAC (f2,f3,f5): %s' % (final_mac_fields(M, N),))
    print('  mac_pairs: %s' % mac_pairs(M, N))
    kp = k_phase_fields(K)
    if kp:
        for e, v in kp.items():
            print('  K-phase end=%08x: %s' % (e, v))
    else:
        print('  K-phase: no rule (requires M=N=64, K>=128, K%128==0)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--report', nargs=3, type=int, metavar=('M', 'N', 'K'))
    ap.add_argument('--scale', type=float, default=0.01)
    ap.add_argument('--table', default=TABLE)
    args = ap.parse_args()
    if args.self_test:
        return self_test(args.table)
    if args.report:
        report(*args.report, scale=args.scale)
        return 0
    ap.print_help()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
