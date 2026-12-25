#!/usr/bin/env python3
"""Build/check the 24-slot GQA prefill bmm model.

  python3 kernels/tae/emit/build_bmm_model.py            # self-test
  python3 kernels/tae/emit/build_bmm_model.py --write    # + bmm24_model.json
  python3 kernels/tae/emit/build_bmm_model.py --emit-c   # + src/tae/tae_bmm24_{data.c,internal.h}
  python3 kernels/tae/emit/build_bmm_model.py --emit-i8  # + src/tae/tae_bmm_i8_{data.c,internal.h} + bmm_i8_model.json

The model is derived read-only from kernels/tae/ir_bmm/bmm48_m16_k*.ir;
nothing here edits the 48-slot IRs or the existing generators.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import bmm_tiling as B  # noqa: E402

MODEL_PATH = os.path.join(HERE, 'bmm24_model.json')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    write = '--write' in argv
    emit_c = '--emit-c' in argv
    emit_i8 = '--emit-i8' in argv
    ok = True
    # self-test: model parses, maps are permutations, chunk pairs match
    for kind in ('qk', 'pv'):
        m = B.BmmModel(kind)
        m.check_perm()
        for terms in (1, 2):
            m.i8_layout(terms)
        print('%-3s A_slot=%-5d B_slot=%-5d C_slot=%-5d A_chunk=0x%x(%d slots) '
              'B_chunk=0x%x(%d slots) fin=%d'
              % (kind, m.A_slot, m.B_slot, m.C_slot, m.A_chunk,
                 m.nA_chunk_slots, m.B_chunk, m.nB_chunk_slots, len(m.fin)))
    if write:
        with open(MODEL_PATH, 'w') as f:
            json.dump(B.model_json(), f, indent=1, sort_keys=True)
        print('wrote %s (%d bytes)' % (MODEL_PATH, os.path.getsize(MODEL_PATH)))
    if emit_c:
        B.emit_c(check=True)
    if emit_i8:
        B.emit_c_i8(check=True)
    print('RESULT: %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
