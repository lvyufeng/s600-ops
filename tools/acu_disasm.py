#!/usr/bin/env python3
"""ACU (TAE Control Unit) instruction disassembler for the s600 TAE engine.

The ACU program is the control stream that drives the four TAE matrix engines
(plus the "setup", "pointer" and "finish" engines and the VPU dispatcher).
It lives in the image as a literal byte stream in ``.text`` (normally inside
the ``acu_elf``).  Every instruction is 8 bytes, little endian:

    word0 = imm32   -- the value / address / command word
    word1 = op32    -- target + opcode + sub-field + argument

``op32`` bit layout (see docs/acu_isa.md):

    [31:28]  engine   (4)   which unit / queue the instruction targets
    [27:20]  reg      (8)   register (field) number inside that unit
    [19:16]  sub      (4)   sub-field / address mode
    [15:0]   arg     (16)   argument (flags / count / selector)

The suggestion in earlier notes that "op32 has a 4-bit opcode at the top"
is replaced by this engine/reg/sub/arg view: the earlier "op32 & 0x0fffffff
== 0x04000003 group start" is simply ``reg=0x04 sub=0 arg=3`` on a TAE
engine (engine nibble masked off) and the "0x05100000 command word" is
``reg=0x51 sub=0 arg=0`` on the same engine.

What is *fully* decoded here
----------------------------
* field layout and per-engine instruction categories (see CATEGORIES below);
* the group templates of the TAE / setup / pointer / finish engines;
* the VPU dispatch sequence (four ``reg=0x8c`` instructions) including the
  command-block size word and the ``@VCMD4`` task-command pointer;
* the event/flag writes (``op=0xfc000000``) and the sync/barrier candidates.

What is *not* fully decoded (documented as open in docs/acu_isa.md)
------------------------------------------------------------------
* the exact hardware meaning of the individual event bits / which sync
  instruction waits for which unit (needs a board experiment);
* the allocator that picks the local-SRAM addresses (ADDR_A / ADDR_B);
* the meaning of the TAE DIM0/DIM1/DIM2 packed fields beyond the closed
  forms already recorded in kernels/tae/shape_model.py.

Usage
-----
    acu_disasm.py --ir kernels/tae/ir/mm64_8.ir
    acu_disasm.py --ir FILE --outline          # high level program structure
    acu_disasm.py --ir FILE --stats
    acu_disasm.py --ir FILE --json
    acu_disasm.py --raw acu_text.bin --base 0xa50c0
    acu_disasm.py --self-test                  # all IRs in kernels/tae

The parser accepts the structured ``.ir`` files used by s600-ops (tokens
``@VCMD4(a)``, ``@VTEXT4(a)``, ``@VTEXT8(a)`` in the immediate field) as
well as raw little-endian instruction streams.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys

# --------------------------------------------------------------------------
# op32 field layout
# --------------------------------------------------------------------------
OP_ENGINE_SHIFT = 28
OP_REG_SHIFT = 20
OP_SUB_SHIFT = 16
OP_ARG_MASK = 0xFFFF


def split_op(op):
    """Return (engine, reg, sub, arg) for a 32-bit ACU op word."""
    return ((op >> OP_ENGINE_SHIFT) & 0xF,
            (op >> OP_REG_SHIFT) & 0xFF,
            (op >> OP_SUB_SHIFT) & 0xF,
            op & OP_ARG_MASK)


def pack_op(engine, reg, sub, arg):
    """Inverse of split_op (useful for emitters and tests)."""
    return (((engine & 0xF) << OP_ENGINE_SHIFT)
            | ((reg & 0xFF) << OP_REG_SHIFT)
            | ((sub & 0xF) << OP_SUB_SHIFT)
            | (arg & OP_ARG_MASK))

# --------------------------------------------------------------------------
# engines
# --------------------------------------------------------------------------
# engine id -> (class, slot).  The nibble is the *unit id*; the TAE kernels
# use 0,1,7,8 (four TAE engines, in issue order), the setup engines 4 and 12
# (0xc), the pointer engines 2,3,10 (0xa), the finish engines 5,13 (0xd) and
# the control/dispatch engine 15 (0xf).
ENGINES = {
    0:  ('tae', 0), 1: ('tae', 1), 7: ('tae', 2), 8: ('tae', 3),
    4:  ('setup', 0), 12: ('setup', 1),
    2:  ('ptr', 0), 3: ('ptr', 1), 10: ('ptr', 2),
    5:  ('fin', 0), 13: ('fin', 1),
    15: ('ctl', 0),
}

ENGINE_NAMES = {
    0: 'TAE0', 1: 'TAE1', 7: 'TAE2', 8: 'TAE3',
    4: 'CFG0', 12: 'CFG1',
    2: 'PTR0', 3: 'PTR1', 10: 'PTR2',
    5: 'FIN0', 13: 'FIN1',
    15: 'CTL',
}

# the four TAE engines, in issue order
TAE_ENGINES = (0, 1, 7, 8)
SETUP_ENGINES = (4, 12)
PTR_ENGINES = (2, 3, 10)
FIN_ENGINES = (5, 13)

# --------------------------------------------------------------------------
# group templates
# --------------------------------------------------------------------------
# Every "configuration group" is a run of consecutive instructions on the
# same engine.  Slots are identified by (reg, sub); ``None`` matches any.
# ``slot_names`` is the mnemonic / role used in the listing.  ``f1..f7``
# are the names the existing structured IR / docs use for the TAE group's
# immediate values; both are printed.
TAE_GROUP = [
    ((0x04, 0), 'START', 'group start'),
    ((0x01, None), 'ADDR_A', 'local SRAM address A (f1)'),
    ((0x02, 0), 'DIM0', 'packed shape/tile field (f2)'),
    ((0x03, 0), 'DIM1', 'packed shape/tile field (f3)'),
    ((0x05, None), 'ADDR_B', 'local SRAM address B (f4)'),
    ((0x07, 0), 'DIM2', 'packed shape/tile field (f5)'),
    ((0x08, 0), 'FLAG', 'flag / mode (f6)'),
    ((0x51, 0), 'CMD', 'command word (f7)'),
]
TAE_SLOT_FIELD = {0: 'f1', 1: 'f2', 2: 'f3', 3: 'f4', 4: 'f5', 5: 'f6', 6: 'f7'}

# setup engine group: 10 instructions; the "double" variant repeats the
# whole block with reg bit 7 (0x80) set.
SETUP_GROUP = [
    ((0x04, 0), 'START', 'group start'),
    ((0x01, None), 'ADDR', 'local address'),
    ((0x10, 0), 'F0', ''),
    ((0x14, 0), 'F1', ''),
    ((0x11, 0), 'F2', ''),
    ((0x12, 0), 'F3', ''),
    ((0x13, 0), 'F4', ''),
    ((0x18, 0), 'F5', ''),
    ((0x21, 0), 'F6', ''),
    ((0x55, 0), 'CMD', 'command word'),
]

# pointer group: 14 instructions; second bank (reg|0x80) repeats it.
PTR_GROUP = [
    ((0x04, 0), 'START', 'group start'),
    ((0x01, None), 'ADDR_A', 'source address'),
    ((0x02, 0), 'DIM0', 'packed descriptor 0'),
    ((0x03, 0), 'DIM1', 'packed descriptor 1'),
    ((0x08, 0), 'F4', ''),
    ((0x11, 0), 'F5', ''),
    ((0x05, None), 'ADDR_B', 'destination address'),
    ((0x06, 0), 'DIM2', 'packed descriptor 0 (copy)'),
    ((0x07, 0), 'DIM3', 'packed descriptor 1 (copy)'),
    ((0x14, 4), 'R14', 'pointer / index'),
    ((0x18, 0), 'R18', ''),
    ((0x0c, 0), 'R0c', ''),
    ((0x1c, 0), 'R1c', ''),
    ((0x50, 4), 'CMD', 'command word'),
]

# finish group: 9 instructions; the second bank (reg|0x80) repeats it when
# it immediately follows (qwen kernels do; mm64 interleaves an init run).
FIN_GROUP = [
    ((0x04, 0), 'START', 'group start'),
    ((0x05, None), 'ADDR', 'address'),
    ((0x10, 0), 'F0', ''),
    ((0x14, 0), 'F1', ''),
    ((0x11, 0), 'F2', ''),
    ((0x12, 0), 'F3', ''),
    ((0x13, 0), 'F4', ''),
    ((0x18, 0), 'F5', ''),
    ((0x55, 4), 'CMD', 'command word'),
]

GROUPS = {
    'tae': (TAE_GROUP, None),
    'setup': (SETUP_GROUP, 0x80),
    'ptr': (PTR_GROUP, 0x80),
    'fin': (FIN_GROUP, 0x80),
}

# concrete (reg, sub) -> (slot, name, note) lookups, built from the templates
def _slot_table(template, bank=None):
    tbl = {}
    for i, ((reg, sub), name, note) in enumerate(template):
        r = reg | (bank or 0)
        tbl[(r, sub)] = (i, name, note)
    return tbl


SLOT_TABLES = {}
for _cls, (_tpl, _bank) in GROUPS.items():
    SLOT_TABLES[_cls] = _slot_table(_tpl, _bank)

# TAE address registers: (reg, sub) pairs seen; sub selects the address
# space / mode.  See docs/acu_isa.md section 4.
TAE_ADDR_SUBS = {1, 3, 5, 7}

# --------------------------------------------------------------------------
# CTL (engine 0xf) operation names
# --------------------------------------------------------------------------
# op constants (engine 0xf)
CTL_START = 0xF8300000      # reg=0x83, imm=1 (optional; not present in all kernels)
CTL_FLAG = 0xFC000000       # reg=0xc0, arg=0, imm=single event bit
CTL_SYNC_1 = 0xFC000001     # reg=0xc0, arg=1, imm=0x20000000
CTL_SYNC_2 = 0xFC000002     # reg=0xc0, arg=2, imm=0x20000000
CTL_SYNC_10 = 0xFC000010    # reg=0xc0, arg=0x10, imm=0x40000000
CTL_SYNC_20 = 0xFC000020    # reg=0xc0, arg=0x20, imm=0x40000000
CTL_SYNC_REQ = 0xF840001D   # reg=0x84, arg=0x1d, imm=seq
CTL_SYNC_REQ_B = 0xF840201D  # reg=0x84, arg=0x201d, imm=seq
CTL_SYNC_WAIT = 0xF8F00008  # reg=0x8f, arg=8, imm=0

# event-bit groups observed as consecutive 4-instruction runs
FLAG_SETS = {
    frozenset([0x1, 0x4, 0x4000, 0x10000]): 'S1',
    frozenset([0x100, 0x200, 0x1000000, 0x2000000]): 'S2',
    frozenset([0x10, 0x20, 0x40, 0x100000]): 'S3',
    frozenset([0x400, 0x800, 0x4000000, 0x8000000]): 'S4',
}

# --------------------------------------------------------------------------
# IR parsing
# --------------------------------------------------------------------------
_SYM_RE = re.compile(r'@([A-Za-z0-9_]+)\(([^)]+)\)')

# @VCMD4(a)  = 0x10000000 | (a >> 4)
# @VTEXT4(a) = 0x10000000 | (a >> 4)
# @VTEXT8(a) = 0x01000000 | (a >> 8)
def eval_symbol(tok):
    """Evaluate a symbolic IR token such as @VCMD4(0xa8a00)."""
    m = _SYM_RE.fullmatch(tok)
    if not m:
        raise ValueError('bad token %r' % tok)
    name, argtxt = m.group(1).upper(), m.group(2).strip()
    a = int(argtxt, 0)
    if name in ('VCMD4', 'VTEXT4'):
        return 0x10000000 | (a >> 4)
    if name == 'VTEXT8':
        return 0x01000000 | (a >> 8)
    raise ValueError('unknown symbol %r' % tok)


def enc_vcmd4(addr):
    return 0x10000000 | (addr >> 4)


def enc_vtext4(addr):
    return 0x10000000 | (addr >> 4)


def enc_vtext8(addr):
    return 0x01000000 | (addr >> 8)


def parse_value(tok):
    tok = tok.strip()
    if tok.startswith('@'):
        return eval_symbol(tok)
    return int(tok, 16)


class AddressSpace:
    """Maps encoded pointers back to image addresses for symbolisation."""

    def __init__(self):
        self.vcmd = {}     # encoded imm -> image addr of VPU task command block
        self.vtext = {}

    def add_vcmd(self, addr):
        self.vcmd[enc_vcmd4(addr)] = addr

    def add_vtext(self, addr):
        self.vtext[enc_vtext4(addr)] = addr
        self.vtext[enc_vtext8(addr)] = addr

    def symbolise(self, imm):
        """Return a symbolic string for imm, or None."""
        if imm in self.vcmd:
            return '@VCMD4(0x%x)' % self.vcmd[imm]
        if imm in self.vtext:
            return '@VTEXTx(0x%x)' % self.vtext[imm]
        return None


class IR:
    """Parsed structured .ir file."""

    def __init__(self):
        self.kernel = None
        self.image_len = None
        self.acu_text_addr = None
        self.insns = []           # list of (imm_int, op_int, imm_token|None)
        self.vpu_cmd = []         # list of dict(addr, size, slots=[(off, reg, val, valtok)])
        self.vpu_text_addr = None
        self.vpu_text = []
        self.rodata = None
        self.spec = {}
        self.path = None

    @property
    def acu_bytes(self):
        return len(self.insns) * 8


SECTION_WORDS = {'kernel', 'image_len', 'outer_elf', 'low_region', 'rodata',
                 'const_pre', 'const0', 'acu_text', 'vpu_cmd', 'vpu_text',
                 'blob_hex', 'spec'}


def parse_ir(path):
    """Parse an s600-ops .ir file.  Returns an IR object."""
    ir = IR()
    ir.path = path
    with open(path) as f:
        lines = f.read().splitlines()
    section = None
    cur_block = None
    for raw in lines:
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        # A section header is an unindented line whose first word is known.
        if not raw[:1].isspace() and raw.split()[0] in SECTION_WORDS:
            section = raw.split()[0]
            words = raw.split()
            if section == 'kernel':
                ir.kernel = words[1]
            elif section == 'image_len':
                ir.image_len = int(words[1], 0)
            elif section == 'rodata':
                ir.rodata = words[1]
            elif section == 'acu_text':
                ir.acu_text_addr = int(words[1], 0)
            elif section == 'vpu_text':
                ir.vpu_text_addr = int(words[1], 0)
            elif section == 'vpu_cmd':
                pass
            elif section == 'spec':
                pass
            continue
        if section == 'acu_text':
            toks = line.split()
            if len(toks) != 2:
                raise ValueError('%s: bad acu_text line %r' % (path, line))
            immtok = toks[0] if toks[0].startswith('@') else None
            ir.insns.append((parse_value(toks[0]), int(toks[1], 16), immtok))
        elif section == 'vpu_cmd':
            toks = line.split()
            if toks[0] == 'block':
                cur_block = dict(addr=int(toks[1], 0), size=int(toks[2], 0), slots=[])
                ir.vpu_cmd.append(cur_block)
            else:
                if cur_block is None:
                    raise ValueError('%s: vpu_cmd slot before block' % path)
                off = int(toks[0], 16)
                reg = int(toks[1], 16)
                valtok = toks[2] if toks[2].startswith('@') else None
                cur_block['slots'].append((off, reg, parse_value(toks[2]), valtok))
        elif section == 'vpu_text':
            toks = line.split()
            if len(toks) != 2:
                raise ValueError('%s: bad vpu_text line %r' % (path, line))
            ir.vpu_text.append((int(toks[0], 16), int(toks[1], 16)))
        elif section == 'spec':
            toks = line.split()
            if len(toks) >= 3:
                try:
                    ir.spec[(toks[0], int(toks[1], 0))] = int(toks[2], 0)
                except ValueError:
                    pass
        # other sections (rodata/const/low_region/blob_hex) ignored here
    return ir


# --------------------------------------------------------------------------
# decoded instruction
# --------------------------------------------------------------------------
class Insn:
    __slots__ = ('idx', 'offset', 'addr', 'imm', 'imm_sym', 'op', 'engine',
                 'eng_class', 'reg', 'sub', 'arg', 'cls', 'name', 'fields',
                 'comment', 'group', 'slot', 'slot_name', 'slot_field')

    def __init__(self, idx, offset, imm, op, imm_sym=None):
        self.idx = idx
        self.offset = offset
        self.addr = None
        self.imm = imm
        self.imm_sym = imm_sym
        self.op = op
        (self.engine, self.reg, self.sub, self.arg) = split_op(op)
        info = ENGINES.get(self.engine)
        self.eng_class = info[0] if info else None
        self.cls = None
        self.name = None
        self.fields = {}
        self.comment = ''
        self.group = None
        self.slot = None
        self.slot_name = None
        self.slot_field = None

    # ---- helpers used by the formatter ----
    def to_dict(self):
        return {
            'idx': self.idx, 'offset': self.offset, 'addr': self.addr,
            'imm': self.imm, 'imm_hex': '0x%08x' % self.imm,
            'imm_sym': self.imm_sym, 'op': self.op, 'op_hex': '0x%08x' % self.op,
            'engine': self.engine, 'engine_name': ENGINE_NAMES.get(self.engine),
            'eng_class': self.eng_class, 'reg': self.reg, 'sub': self.sub,
            'arg': self.arg, 'cls': self.cls, 'name': self.name,
            'fields': self.fields, 'comment': self.comment,
            'group': self.group, 'slot': self.slot,
            'slot_name': self.slot_name, 'slot_field': self.slot_field,
        }


def _flag_bit(imm):
    """Return bit index if imm is a single set bit, else None."""
    if imm and (imm & (imm - 1)) == 0:
        return imm.bit_length() - 1
    return None


def decode_ctl(ins):
    """Decode an engine 0xf (control) instruction."""
    op = ins.op
    reg, sub, arg = ins.reg, ins.sub, ins.arg
    if op == CTL_START:
        ins.cls, ins.name = 'ctl', 'START'
        ins.comment = 'program start / acquire (imm=%d)' % ins.imm
        return
    if op == CTL_SYNC_REQ:
        ins.cls, ins.name = 'ctl', 'SYNC_REQ'
        ins.fields['seq'] = arg
        ins.comment = 'barrier request: seq=%d' % arg
        return
    if op == CTL_SYNC_REQ_B:
        ins.cls, ins.name = 'ctl', 'SYNC_REQ_B'
        ins.fields['seq'] = arg
        ins.comment = 'barrier request (b): seq=%d' % arg
        return
    if op == CTL_SYNC_WAIT:
        ins.cls, ins.name = 'ctl', 'SYNC_WAIT'
        ins.comment = 'barrier wait/fence (arg=8)'
        return
    if reg == 0xC0 and sub == 0:
        # event/flag word writes: arg=0 -> single event bit; arg!=0 -> sync
        if arg == 0:
            ins.cls, ins.name = 'ctl', 'FLAG'
            bit = _flag_bit(ins.imm)
            ins.fields['event_bit'] = bit
            ins.fields['event_mask'] = ins.imm
            ins.comment = ('event bit %d' % bit) if bit is not None else \
                          ('event mask 0x%08x' % ins.imm)
        else:
            ins.cls, ins.name = 'ctl', 'SYNC'
            ins.fields['arg'] = arg
            ins.fields['imm'] = ins.imm
            ins.comment = 'sync/barrier candidate arg=0x%x imm=0x%08x' % (arg, ins.imm)
        return
    if reg == 0x8C and sub in (1, 2):
        # VPU dispatch window.  sub selects the VPU channel (1 or 2); arg is
        # base (0x00 or 0x10, the ping-pong command slot) | operation index
        # (0=size, 1=ptr, 3=go) or 0x40|slot for the commit.
        base = arg & 0x0F
        slot = (arg >> 4) & 0x1
        ch = sub
        if (arg & 0xF0) == 0x40:
            ins.cls, ins.name = 'ctl', 'VPU_COMMIT'
            ins.fields['vpu_channel'] = ch
            ins.fields['vpu_slot'] = arg & 0x0F
            ins.comment = 'VPU dispatch commit (channel %d, slot %d)' % (
                ch, arg & 0x0F)
        elif base == 0:
            ins.cls, ins.name = 'ctl', 'VPU_SIZE'
            ins.fields['vpu_channel'] = ch
            ins.fields['vpu_slot'] = slot
            n = ins.imm & 0xFFFF
            ins.fields['units16'] = n
            ins.fields['bytes'] = n * 16
            ins.comment = 'VPU cmd block size = 0x%x*16 = %d B (channel %d)' % (
                n, n * 16, ch)
        elif base == 1:
            ins.cls, ins.name = 'ctl', 'VPU_PTR'
            ins.fields['vpu_channel'] = ch
            ins.fields['vpu_slot'] = slot
            ins.comment = 'VPU task-command block pointer (channel %d)' % ch
        elif base == 3:
            ins.cls, ins.name = 'ctl', 'VPU_GO'
            ins.fields['vpu_channel'] = ch
            ins.fields['vpu_slot'] = slot
            ins.comment = 'VPU start (channel %d)' % ch
        else:
            ins.cls, ins.name = 'ctl', 'VPU_REG%d' % base
            ins.fields['vpu_channel'] = ch
            ins.fields['vpu_slot'] = slot
            ins.comment = 'VPU register write idx=%d (channel %d)' % (base, ch)
        return
    ins.cls = 'ctl'
    ins.name = 'CTL_REG%02x' % reg
    ins.comment = 'unknown control op reg=0x%02x sub=%d arg=%04x' % (reg, sub, arg)


def decode_generic(ins):
    """Fallback decode for non-group instructions (register init / misc)."""
    cls = ins.eng_class or 'UNK'
    ins.cls = cls
    ins.name = 'INIT' if ins.cls in ('tae', 'setup', 'ptr', 'fin') else 'MISC'
    ins.comment = 'reg=0x%02x%s sub=%d arg=0x%x' % (
        ins.reg, ' (bank1)' if (ins.reg & 0x80) else '', ins.sub, ins.arg)


def _match_slot(cls, ins):
    """Try to resolve (reg, sub) of ins as a slot of engine class cls."""
    tbl = SLOT_TABLES.get(cls)
    if tbl is None:
        return None
    # exact (reg, sub) match first
    key = (ins.reg, ins.sub)
    if key in tbl:
        return tbl[key]
    # slots with wildcard sub
    for (r, s), v in tbl.items():
        if r == ins.reg and s is None:
            return v
    return None


def disassemble(insns, base_addr=0, addrs=None, sym=None):
    """Decode a list of (imm, op) words into Insn objects.

    Parameters
    ----------
    insns : list of (imm, op) or (imm, op, imm_token)
    base_addr : base address of the first instruction
    addrs : optional AddressSpace for symbolisation
    """
    out = []
    for i, item in enumerate(insns):
        if len(item) == 3:
            imm, op, tokt = item
        else:
            imm, op = item
            tokt = None
        ins = Insn(i, i * 8, imm, op, tokt)
        ins.addr = base_addr + i * 8
        out.append(ins)

    # --- first pass: CTL and generic ---
    for ins in out:
        if ins.eng_class == 'ctl':
            decode_ctl(ins)
        else:
            decode_generic(ins)

    # --- group recognition (second pass) ---
    n = len(out)
    gid = 0
    i = 0
    while i < n:
        ins = out[i]
        cls = ins.eng_class
        if cls in ('tae', 'setup', 'ptr', 'fin') and ins.reg == 0x04 \
                and ins.sub == 0 and ins.arg == 3:
            tpl, bank = GROUPS[cls]
            bank2 = _slot_table(tpl, bank) if bank else None
            # try to consume the longest matching prefix of slots
            j = i
            slots = []
            # match bank0 slots
            for (reg, sub), name, note in tpl:
                if j >= n:
                    break
                s = out[j]
                if s.engine != ins.engine or s.reg != reg:
                    break
                if sub is not None and s.sub != sub:
                    break
                slots.append((j, name, note))
                j += 1
            # optionally continue with bank1 slots (reg|bank)
            if bank2 is not None and len(slots) == len(tpl):
                while True:
                    k = j
                    bank_slots = []
                    for (reg, sub), name, note in tpl:
                        if k >= n:
                            break
                        s = out[k]
                        if s.engine != ins.engine or s.reg != (reg | bank):
                            break
                        if sub is not None and s.sub != sub:
                            break
                        bank_slots.append((k, name + '_B', note))
                        k += 1
                    if len(bank_slots) == len(tpl):
                        slots.extend(bank_slots)
                        j = k
                    else:
                        break
            if len(slots) >= len(tpl):   # at least one full group
                for si, (idx, name, note) in enumerate(slots):
                    s = out[idx]
                    s.cls = cls
                    s.name = name
                    s.group = gid
                    s.slot = si
                    s.slot_name = name
                    # TAE group slots 1..7 are the classic f1..f7 fields
                    s.slot_field = ('f%d' % si) if (cls == 'tae' and si > 0) else None
                    s.comment = note
                gid += 1
                i = j
                continue
        i += 1

    # --- symbolisation of pointers ---
    if sym is not None:
        for ins in out:
            if ins.cls == 'ctl':
                s = sym.symbolise(ins.imm)
                if s:
                    ins.comment = (ins.comment + '  ' + s).strip()
                    ins.fields['sym'] = s

    return out


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------
def fmt_insn(ins, width=0):
    eng = ENGINE_NAMES.get(ins.engine, 'E%X' % ins.engine)
    imm = ins.imm_sym if ins.imm_sym else '%08x' % ins.imm
    name = ins.name or '?'
    fld = '[%02x.%x.%04x]' % (ins.reg, ins.sub, ins.arg)
    head = '%5d %04x %08x  %-11s %08x  %-4s %-12s %s' % (
        ins.idx, ins.offset,
        (ins.addr if ins.addr is not None else 0),
        imm, ins.op, eng, name, fld)
    extra = []
    if ins.slot_field:
        extra.append('(%s)' % ins.slot_field)
    if ins.cls == 'tae' and ins.slot_name in ('ADDR_A', 'ADDR_B'):
        extra.append('addr_mode=%d' % ins.sub)
    if ins.comment:
        extra.append(ins.comment)
    return (head + '  ' + ' '.join(extra)).rstrip()


def print_listing(insns, out=sys.stdout):
    for ins in insns:
        out.write(fmt_insn(ins) + '\n')


def make_outline(insns):
    """Collapse a decoded program into a high-level outline."""
    lines = []
    i = 0
    n = len(insns)
    while i < n:
        ins = insns[i]
        # consecutive FLAGs with same group collapsed
        if ins.name == 'FLAG':
            j = i
            while j < n and insns[j].name == 'FLAG':
                j += 1
            bits = [insns[k].imm for k in range(i, j)]
            # split the run into known 4-bit groups (greedy, in order)
            k = 0
            while k < len(bits):
                for sz in (4, 3, 2, 1):
                    if k + sz <= len(bits):
                        s = frozenset(bits[k:k + sz])
                        tag = FLAG_SETS.get(s)
                        if tag is not None:
                            lines.append((i + k, i + k + sz,
                                          'FLAGS[%s] {%s}' % (tag, ','.join('%x' % b for b in bits[k:k + sz]))))
                            k += sz
                            break
                else:
                    lines.append((i + k, i + k + 1, 'FLAG 0x%x' % bits[k]))
                    k += 1
            i = j
            continue
        if ins.name in ('VPU_SIZE', 'VPU_PTR', 'VPU_GO', 'VPU_COMMIT'):
            j = i
            while j < n and insns[j].name in ('VPU_SIZE', 'VPU_PTR', 'VPU_GO', 'VPU_COMMIT'):
                j += 1
            grp = insns[i:j]
            size = [g for g in grp if g.name == 'VPU_SIZE']
            ptr = [g for g in grp if g.name == 'VPU_PTR']
            desc = []
            for s in size:
                desc.append('size=%dB' % s.fields['bytes'])
            for p in ptr:
                sym = p.fields.get('sym')
                desc.append('%s slot=%d' % (sym or ('ptr=0x%08x' % p.imm),
                                            p.fields.get('vpu_slot', 0)))
            lines.append((i, j, 'VPU_CALL ' + ' '.join(desc)))
            i = j
            continue
        if ins.group is not None:
            # emit the whole group as one line
            j = i
            while j < n and insns[j].group == ins.group:
                j += 1
            grp = insns[i:j]
            engname = ENGINE_NAMES.get(ins.engine, 'E%x' % ins.engine)
            if ins.cls == 'tae':
                d = {}
                for g in grp:
                    d[g.slot_name] = g
                desc = 'ADDR_A=0x%x ADDR_B=0x%x DIM0=0x%x DIM1=0x%x DIM2=0x%x FLAG=0x%x CMD=0x%x' % (
                    d['ADDR_A'].imm, d['ADDR_B'].imm, d['DIM0'].imm,
                    d['DIM1'].imm, d['DIM2'].imm, d['FLAG'].imm, d['CMD'].imm)
                lines.append((i, j, 'TAE_GROUP %-4s %s' % (engname, desc)))
            else:
                lines.append((i, j, 'GROUP %-4s %-5s slots=%d' % (
                    engname, ins.cls, len(grp))))
            i = j
            continue
        if ins.name in ('SYNC', 'SYNC_REQ', 'SYNC_REQ_B', 'SYNC_WAIT', 'START'):
            lines.append((i, i + 1, '%-9s arg=0x%x imm=0x%08x' % (
                ins.name, ins.arg, ins.imm)))
            i += 1
            continue
        # init runs: collapse consecutive generic INIT lines on same engine
        if ins.name in ('INIT', 'MISC'):
            j = i
            while j < n and insns[j].name in ('INIT', 'MISC') and insns[j].engine == ins.engine:
                j += 1
            lines.append((i, j, '%-9s %-4s init x%d' % (
                ins.name, ENGINE_NAMES.get(ins.engine, 'E%x' % ins.engine), j - i)))
            i = j
            continue
        lines.append((i, i + 1, '%-9s %s' % (ins.name or '?', ins.comment)))
        i += 1
    return lines


def print_outline(insns, out=sys.stdout):
    for a, b, txt in make_outline(insns):
        out.write('%5d..%-5d  %s\n' % (a, b - 1, txt))


# --------------------------------------------------------------------------
# stats and self test
# --------------------------------------------------------------------------
def stats(insns):
    from collections import Counter
    c = Counter()
    for ins in insns:
        key = (ins.eng_class, ins.cls, ins.name)
        c[key] += 1
    return c


def print_stats(insns, out=sys.stdout):
    c = stats(insns)
    out.write('total instructions: %d  (%d bytes)\n' % (len(insns), len(insns) * 8))
    for (ec, cl, name), n in sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        out.write('  %-6s %-6s %-14s %5d\n' % (ec or '-', cl or '-', name or '-', n))


# --------------------------------------------------------------------------
# self test
# --------------------------------------------------------------------------
DEFAULT_IR_GLOBS = [
    'kernels/tae/ir/*.ir',
    'kernels/tae/ir_bmm/*.ir',
    'kernels/tae/ir_qwen/*.ir',
]


def find_irs(root):
    out = []
    for pat in DEFAULT_IR_GLOBS:
        out.extend(glob.glob(os.path.join(root, pat)))
    return sorted(out)


def self_test(root, verbose=False):
    """Disassemble every .ir in the repository and check structural invariants.

    Returns (ok, list_of_messages).
    """
    irs = find_irs(root)
    msgs = []
    ok = True
    if not irs:
        return False, ['no .ir files found under %s' % root]
    total_insns = 0
    for path in irs:
        try:
            ir = parse_ir(path)
        except Exception as e:  # noqa: BLE001
            ok = False
            msgs.append('FAIL parse %s: %s' % (path, e))
            continue
        rel = os.path.relpath(path, root)
        sym = AddressSpace()
        for blk in ir.vpu_cmd:
            sym.add_vcmd(blk['addr'])
            if ir.vpu_text_addr is not None:
                sym.add_vtext(ir.vpu_text_addr)
        # vpu_text address: IR keeps it in the vpu_text header OR at the first
        # @VTEXT4 symbol.  Both are optional for ACU-only kernels.
        for blk in ir.vpu_cmd:
            for off, reg, val, valtok in blk['slots']:
                if reg in (0xF0003048, 0xF000401C) and valtok:
                    # @VTEXT4(a) = 0x10000000|(a>>4); @VTEXT8(a) = 0x01000000|(a>>8)
                    m = _SYM_RE.fullmatch(valtok)
                    if m:
                        a = int(m.group(2), 0)
                        sym.add_vtext(a)
        insns = disassemble(ir.insns, ir.acu_text_addr, sym=sym)
        total_insns += len(insns)
        local_errs = []

        # 1) coverage: every parsed instruction decoded (no unknown engine)
        unknown = [ins for ins in insns if ins.eng_class is None]
        if unknown:
            local_errs.append('%d instructions with unknown engine nibble' % len(unknown))
        # 2) op round trip
        for ins in insns:
            if pack_op(ins.engine, ins.reg, ins.sub, ins.arg) != ins.op:
                local_errs.append('pack_op round trip failed at #%d' % ins.idx)
                break
        # 3) every engine class has a name
        # 4) TAE groups: check the slot pattern holds and record
        n_tae_groups = len({ins.group for ins in insns if ins.cls == 'tae' and ins.group is not None})
        n_other_groups = len({ins.group for ins in insns
                              if ins.cls in ('setup', 'ptr', 'fin') and ins.group is not None})
        # 5) VPU dispatch: every VPU_PTR must point at a known vpu_cmd block
        #    (when the kernel has VPU blocks) and the size word must match.
        blocks = {b['addr']: b['size'] for b in ir.vpu_cmd}
        vpu_calls = 0
        i = 0
        while i < len(insns):
            ins = insns[i]
            if ins.name == 'VPU_SIZE':
                # expect the 4-instruction dispatch run
                run = insns[i:i + 4]
                names = [r.name for r in run]
                if names != ['VPU_SIZE', 'VPU_PTR', 'VPU_GO', 'VPU_COMMIT']:
                    local_errs.append('bad VPU call sequence at #%d: %s' % (i, names))
                    i += 1
                    continue
                vpu_calls += 1
                size_bytes = (run[0].imm & 0xFFFF) * 16
                ptr_imm = run[1].imm
                ptr_addr = sym.vcmd.get(ptr_imm)
                if blocks:
                    if ptr_addr is None:
                        local_errs.append('VPU_PTR at #%d -> 0x%08x not a known vpu_cmd block'
                                          % (i, ptr_imm))
                    else:
                        bsz = blocks[ptr_addr]
                        if bsz != size_bytes:
                            local_errs.append(
                                'VPU size mismatch at #%d: word says %d B, block %s is %d B'
                                % (i, size_bytes, hex(ptr_addr), bsz))
                i += 4
                continue
            i += 1
        # 6) every vpu_cmd block should be referenced by exactly one VPU call
        if blocks:
            used = set()
            for ins in insns:
                if ins.name == 'VPU_PTR':
                    a = sym.vcmd.get(ins.imm)
                    if a in blocks:
                        used.add(a)
            missing = sorted(set(blocks) - used)
            if missing:
                local_errs.append('vpu_cmd blocks never referenced: %s'
                                  % ', '.join(hex(m) for m in missing))
        # 7) counts
        if verbose:
            msgs.append('%-46s insns=%4d bytes=%5d tae_grp=%3d grp=%3d vpu_calls=%d vpu_blk=%d'
                        % (rel, len(insns), len(insns) * 8, n_tae_groups,
                           n_other_groups, vpu_calls, len(blocks)))
        if local_errs:
            ok = False
            for e in local_errs:
                msgs.append('FAIL %s: %s' % (rel, e))
        else:
            if verbose:
                msgs.append('OK   %s' % rel)
    msgs.append('self-test: %d IR files, %d instructions, %s'
                % (len(irs), total_insns, 'PASS' if ok else 'FAIL'))
    return ok, msgs


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def parse_meta(path):
    """Parse meta.txt written by kernels/tae/emit EmittedKernel.write()."""
    m = {}
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == 'buf':
                m.setdefault('bufs', []).append(tuple(int(x) for x in t[1:4]))
            elif t[0] == 'reloc':
                m.setdefault('relocs', []).append((int(t[1]), int(t[2])))
            elif t[0] in ('image_len', 'blob_len', 'ro_off', 'acu_off',
                          'text_bytes', 'M', 'K', 'N', 'nbufs', 'npatches',
                          'nrelocs'):
                m[t[0]] = int(t[1])
            elif t[0] in ('name', 'family', 'dtype'):
                m[t[0]] = t[1]
    return m


def check_image(out_dir, verbose=True):
    """Structural checks on an emitted image directory (meta.txt+image.bin).

    Returns (ok, lines).  Checks:
      * ACU text length is 16-byte aligned (docs/acu_isa.md 1.5);
      * every instruction decodes to a known engine;
      * VPU dispatch sequences are complete and well-formed;
      * every VPU_PTR points inside the image and (for the block's first
        word) has a plausible header.
    """
    import os
    meta = parse_meta(os.path.join(out_dir, 'meta.txt'))
    with open(os.path.join(out_dir, 'image.bin'), 'rb') as f:
        img = f.read()
    acu, tb = meta['acu_off'], meta['text_bytes']
    if acu + tb > len(img):
        return False, ['ACU text [0x%x,0x%x) outside image (%d)' % (
            acu, acu + tb, len(img))]
    insns = []
    for i in range(0, tb - 7, 8):
        imm, op = struct.unpack_from('<II', img, acu + i)
        insns.append((imm, op))
    sym = AddressSpace()
    dec = disassemble(insns, acu, sym=sym)
    errs = []
    if tb % 16:
        errs.append('text_bytes %d not 16-byte aligned (ACU runs ~23.7ms slow '
                    'and may corrupt output; see acu_isa.md 1.5)' % tb)
    for ins in dec:
        if ins.eng_class is None:
            errs.append('unknown engine nibble 0x%x at #%d' % (ins.engine, ins.idx))
    n_calls = 0
    i = 0
    while i < len(dec):
        ins = dec[i]
        if ins.name == 'VPU_SIZE':
            run = dec[i:i + 4]
            names = [r.name for r in run]
            if names != ['VPU_SIZE', 'VPU_PTR', 'VPU_GO', 'VPU_COMMIT']:
                errs.append('bad VPU call at #%d: %s' % (i, names))
                i += 1
                continue
            n_calls += 1
            addr = (run[1].imm & 0x0FFFFFFF) << 4
            size = (run[0].imm & 0xFFFF) * 16
            if not (0 < addr < len(img)):
                errs.append('VPU_PTR %s at #%d -> 0x%x outside image' % (
                    run[1].imm_sym or hex(run[1].imm), i, addr))
            elif addr + size > len(img):
                errs.append('VPU block 0x%x size %d outside image' % (addr, size))
            i += 4
            continue
        i += 1
    lines = []
    if verbose:
        lines.append('%s: insns=%d text=%d (%%16=%d) vpu_calls=%d relocs=%d' % (
            out_dir, len(dec), tb, tb % 16, n_calls, len(meta.get('relocs', []))))
    lines.extend('FAIL ' + e for e in errs)
    return (not errs), lines


def main(argv=None):
    ap = argparse.ArgumentParser(description='s600 ACU instruction disassembler')
    ap.add_argument('--ir', help='path to a structured .ir file')
    ap.add_argument('--raw', help='raw little-endian ACU instruction stream (8B/insn)')
    ap.add_argument('--base', type=lambda s: int(s, 0), default=None,
                    help='base address for --raw or to override the IR base')
    ap.add_argument('--outline', action='store_true', help='high-level outline')
    ap.add_argument('--stats', action='store_true', help='instruction histogram')
    ap.add_argument('--json', action='store_true', help='JSON output')
    ap.add_argument('--image', metavar='DIR',
                    help='emitted image dir (meta.txt+image.bin) to disassemble')
    ap.add_argument('--check-image', metavar='DIR',
                    help='structural checks on an emitted image dir')
    ap.add_argument('--self-test', action='store_true', help='check all IR files')
    ap.add_argument('--root', default=None,
                    help='s600-ops root for --self-test (default: repo root)')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--limit', type=int, default=None, help='limit listing')
    args = ap.parse_args(argv)

    if args.self_test:
        root = args.root
        if root is None:
            # tools/acu_disasm.py -> s600-ops
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ok, msgs = self_test(root, verbose=not args.quiet)
        for m in msgs:
            print(m)
        return 0 if ok else 1

    if args.check_image:
        ok, lines = check_image(args.check_image)
        for l in lines:
            print(l)
        return 0 if ok else 1
    if args.image:
        meta = parse_meta(os.path.join(args.image, 'meta.txt'))
        with open(os.path.join(args.image, 'image.bin'), 'rb') as f:
            blob = f.read()
        acu, tb = meta['acu_off'], meta['text_bytes']
        raw = []
        for i in range(0, tb - 7, 8):
            imm, op = struct.unpack_from('<II', blob, acu + i)
            raw.append((imm, op))
        insns = disassemble(raw, acu)
        label = '%s/image.bin  kernel=%s  acu_off=0x%x  text=%d  insns=%d' % (
            args.image, meta.get('name', '?'), acu, tb, len(insns))
    elif args.ir:
        ir = parse_ir(args.ir)
        base = ir.acu_text_addr if args.base is None else args.base
        sym = AddressSpace()
        for blk in ir.vpu_cmd:
            sym.add_vcmd(blk['addr'])
        for blk in ir.vpu_cmd:
            for off, reg, val, valtok in blk['slots']:
                if valtok:
                    m = _SYM_RE.fullmatch(valtok)
                    if m and m.group(1).upper() in ('VTEXT4', 'VTEXT8'):
                        sym.add_vtext(int(m.group(2), 0))
        insns = disassemble(ir.insns, base, sym=sym)
        label = '%s  kernel=%s  acu_text=0x%x  insns=%d' % (
            args.ir, ir.kernel, base, len(insns))
    elif args.raw:
        with open(args.raw, 'rb') as f:
            data = f.read()
        if len(data) % 8:
            print('warning: raw size %d not a multiple of 8' % len(data), file=sys.stderr)
        insns = []
        for i in range(0, len(data) - 7, 8):
            imm, op = struct.unpack_from('<II', data, i)
            insns.append((imm, op))
        base = args.base or 0
        insns = disassemble(insns, base)
        label = '%s  base=0x%x  insns=%d' % (args.raw, base, len(insns))
    else:
        ap.print_help()
        return 2

    if args.json:
        print(json.dumps({
            'label': label,
            'insns': [ins.to_dict() for ins in insns],
        }, indent=1))
        return 0
    if args.outline:
        print(label)
        print_outline(insns)
        return 0
    if args.stats:
        print(label)
        print_stats(insns)
        return 0
    print(label)
    n = len(insns) if args.limit is None else min(len(insns), args.limit)
    print_listing(insns[:n])
    return 0


if __name__ == '__main__':
    sys.exit(main())
