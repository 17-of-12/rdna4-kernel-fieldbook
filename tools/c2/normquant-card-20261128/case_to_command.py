#!/usr/bin/env python3
"""case_to_command.py - convert the t=1 walk check.case into a command.def.

The HAL testbench runs at most ONE kernel launch per check.case, which makes
the 1739-launch walk unrunnable as a case (card trap hit 2026-11-28:
compile ok, runtime reject "exactly one kernel launch per case"). The
scenario dialect lifts the limit: a command.def body may contain any number
of sequential kernel.launch, and check.scenario materializes file inputs,
times the product, and supports check.compare of two command arms.

This converter is mechanical. Given a module whose body is a flat,
straight-line check.case (as emitted by build_capture.py), it emits:

  - every check.file.read.npy       -> a command launch argument
  - the arena check.generate.fill   -> a launch argument (zeroed by the
    scenario trial via check.generate.fill, exactly as the case did)
  - other check.generate.fill(0)    -> subspans (buffer.view) of ONE
    buffer.alloca<global> pool, zeroed by one @nq_memset launch
  - every check.tensor.view %pw     -> buffer.view at a constant offset
  - every check.literal             -> index.constant / scalar.constant
  - every check.file.write.npy      -> a subspan of the %capbuf launch
    argument + one @nq_copy launch, inserted at the capture point
  - check.return                    -> command.return

The walk's own launches appear verbatim (same order, same arguments). The
only additions are the pool memset and the capture copies, which touch
memory disjoint from the walk state, and are identical in both arms, so the
capture instrumentation is symmetric.

usage:  case_to_command.py <module.loom> <cmdname> <outdir> [--fills-as-args]
                           [--no-capbuf]
writes: <outdir>/<cmdname>.loom   (target decls + helpers + command.def)
        <outdir>/<cmdname>.meta.json  (args, pool, captures - for builders)

--fills-as-args: every check.generate.fill(0) becomes a launch argument
  (zeroed by the scenario trial) instead of a pool subspan - no pool, no
  nq_memset prologue launch. For timing chains: the extra memset launch
  would break the strict chain match, and the fill destinations are fully
  overwritten by the first chain launches anyway (contents unmeasured).
--no-capbuf: omit the %capbuf launch argument (timing modules have no
  captures).
"""
import json
import os
import re
import sys

CASE_RE = re.compile(r"^check\.case public @(\w+) \{")
FILL_RE = re.compile(
    r"^  %(\w+) = check\.generate\.fill value\(([^)]*)\) : "
    r"tensor<(\d+(?:x\d+)*)x(i\d+|f\d+)>$")  # N-dim extents flattened
VIEW_RE = re.compile(
    r"^  %(\w+) = check\.tensor\.view %(\w+) offset\((\d+)\) : "
    r"tensor<(\d+)x(i\d+|f\d+)> -> tensor<(\d+)x(i\d+|f\d+)>$")
READ_RE = re.compile(
    r"^  %(\w+) = check\.file\.read\.npy path\(\"([^\"]+)\"\) : "
    r"tensor<(\d+)x(i\d+|f\d+)>$")
LIT_I_RE = re.compile(r"^  %(\w+) = check\.literal value\((-?\d+)\) : index$")
LIT_S_RE = re.compile(r"^  %(\w+) = check\.literal value\((-?\d+)\) : i(\d+)$")
WRITE_RE = re.compile(
    r"^  check\.file\.write\.npy value\(%(\w+)\) path\(\"([^\"]+)\"\) "
    r"mode\(always\) : tensor<(\d+)x(i\d+|f\d+)>$")
LAUNCH_RE = re.compile(
    r"^  kernel\.launch @(\w+)(?:\[(.*?)\])?\((.*?)\) : \[(.*?)\]\((.*?)\)$")

ALIGN = 256
ARENA = "%arena"          # the case's 9.29 GB arena fill name


def align_up(n, a=ALIGN):
    return (n + a - 1) // a * a


def bytes_per(elem):
    return {"i8": 1, "f16": 2, "i16": 2, "bf16": 2,
            "i32": 4, "f32": 4, "i64": 8, "f64": 8}[elem]


class Conv:
    def __init__(self):
        self.args = []            # [{name, path, cnt, elem, kind}]
        self.arg_of = {}          # %name -> launch arg index
        self.fills = {}           # %name -> (offset, cnt, elem) in pool
        self.pool_off = 0
        self.views = {}           # %name -> (src, off, cnt, elem)
        self.caps = []            # [{n, src, off, cnt, elem, cpath}]
        self.cap_off = 0
        self.lines = []
        self.kernels = set()
        self.cap_n = 0

    def emit_fill(self, name, cnt, elem):
        off = self.pool_off
        self.pool_off = align_up(off + cnt * bytes_per(elem))
        self.fills[name] = (off, cnt, elem)
        self.lines.append(f"  %{name}_off = index.constant {off} : offset")
        self.lines.append(f"  %{name} = buffer.view %pool[%{name}_off] : "
                          f"buffer -> view<{cnt}x{elem}>")

    def emit_view(self, name, src, off, cnt, elem):
        assert src == "pw", f"view of non-pack source %src={src} (unexpected)"
        self.views[name] = (src, off, cnt, elem)
        self.lines.append(f"  %{name}_off = index.constant {off} : offset")
        self.lines.append(f"  %{name} = buffer.view %pw[%{name}_off] : "
                          f"buffer -> view<{cnt}x{elem}>")

    def emit_cap(self, src, cnt, elem, cpath):
        nbytes = cnt * bytes_per(elem)
        assert nbytes % 4 == 0, f"capture not word aligned: {cpath}"
        off = self.cap_off
        self.cap_off = align_up(off + nbytes)
        n = self.cap_n
        self.cap_n += 1
        self.caps.append({"n": n, "src": src, "off": off, "cnt": cnt,
                          "elem": elem, "cpath": cpath, "bytes": nbytes})
        self.lines.append(f"  %cap{n}_off = index.constant {off} : offset")
        self.lines.append(f"  %cap{n} = buffer.view %capbuf[%cap{n}_off] : "
                          f"buffer -> view<{cnt}x{elem}>")
        words = nbytes // 4
        # resolve the source's parent buffer + absolute offset
        base = src.lstrip("%")
        if base in self.fills:
            parent, poff = "pool", self.fills[base][0]
            offssa = f"%{base}_off"
        elif base in self.views:
            parent, poff = "pw", self.views[base][1]
            offssa = f"%{base}_off"
        elif base in self.arg_of:
            parent, poff = base, 0
            offssa = "%off0"
        else:
            raise RuntimeError(f"capture source unresolved: {src}")
        self.lines.append(f"  %pc{n} = index.constant {words} : index")
        self.lines.append(
            f"  kernel.launch @nq_copy[%pc{n}](%pc{n}, %{parent}, {offssa}, "
            f"%capbuf, %cap{n}_off) : [index](index, buffer, offset, buffer, offset)")
        return n


HELPERS = """
// normquant window scenario helpers (identical in both arms; the walk's
// own launches are untouched - these only zero the small scratch pool and
// copy capture points out to the %capbuf argument). Template params are
// config-scope only; body sizes come from the launch signature, the
// standard live-program pattern (cf. g_quant_q8's view<[%rows]x...>).

kernel.def @nq_memset(%words: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c8191 = index.constant 8191 : index
  %c8192 = index.constant 8192 : index
  %wgt = index.add %words, %c8191 : index
  %wgs = index.div %wgt, %c8192 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%words_arg: index, %dst: buffer, %dst_off: offset) {
  %c0i = index.constant 0 : index
  %c1i = index.constant 1 : index
  %c32 = index.constant 32 : index
  %c8192 = index.constant 8192 : index
  %zb = scalar.constant 0 : i32
  %wgid = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %dv = buffer.view %dst[%dst_off] : buffer -> view<[%words_arg]xi32>
  scf.for %j = [%c0i to %c32 step %c1i] {
    %base = index.mul %wgid, %c8192 : index
    %lane = index.mul %tid, %c32 : index
    %ij = index.add %lane, %j : index
    %i = index.add %base, %ij : index
    // the ceil-div workgroup count overshoots on unaligned words, so the
    // store must be guarded (live-program idiom: index.cmp + scf.if +
    // index.assume lt - the raw origin does not prove the view bound)
    %ok = index.cmp ult, %i, %words_arg : index
    scf.if %ok {
      %ib = index.assume %i [lt(%i, %words_arg)] : index
      view.store %zb, %dv[%ib] : i32, view<[%words_arg]xi32>
    }
  }
  kernel.return
}

kernel.def @nq_copy(%words: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c8191 = index.constant 8191 : index
  %c8192 = index.constant 8192 : index
  %wgt = index.add %words, %c8191 : index
  %wgs = index.div %wgt, %c8192 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%words_arg: index, %src: buffer, %src_off: offset, %dst: buffer, %dst_off: offset) {
  %c0i = index.constant 0 : index
  %c1i = index.constant 1 : index
  %c32 = index.constant 32 : index
  %c8192 = index.constant 8192 : index
  %wgid = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %sv = buffer.view %src[%src_off] : buffer -> view<[%words_arg]xi32>
  %dv = buffer.view %dst[%dst_off] : buffer -> view<[%words_arg]xi32>
  scf.for %j = [%c0i to %c32 step %c1i] {
    %base = index.mul %wgid, %c8192 : index
    %lane = index.mul %tid, %c32 : index
    %ij = index.add %lane, %j : index
    %i = index.add %base, %ij : index
    // guarded like nq_memset: the copy is launched with 1152/2304 words
    // (the capture row sizes), far below one 8192-word workgroup, so the
    // unguarded tile would read/write past the view bound
    %ok = index.cmp ult, %i, %words_arg : index
    scf.if %ok {
      %ib = index.assume %i [lt(%i, %words_arg)] : index
      %w = view.load %sv[%ib] : view<[%words_arg]xi32> -> i32
      view.store %w, %dv[%ib] : i32, view<[%words_arg]xi32>
    }
  }
  kernel.return
}
"""


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    fills_as_args = "--fills-as-args" in flags
    no_capbuf = "--no-capbuf" in flags
    src, cmd, outdir = argv[0], argv[1], argv[2]
    lines = open(src).read().splitlines()
    ci = None
    for i, ln in enumerate(lines):
        if CASE_RE.match(ln):
            ci = i
            break
    assert ci is not None, "no check.case found"
    header = lines[:ci]
    depth = 0
    body_end = None
    for i in range(ci, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0:
            body_end = i
            break
    body = lines[ci + 1:body_end]

    c = Conv()
    for ln in body:
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        if s.startswith("check.requires"):
            continue
        m = FILL_RE.match(ln)
        if m:
            name, fval, ext, elem = (m.group(1), m.group(2),
                                     m.group(3), m.group(4))
            # the pool is zeroed by the nq_memset prologue, so only zero
            # fills are representable - the real walk case uses only 0/0.0
            assert fval in ("0", "0.0"), f"non-zero fill {fval!r}"
            cnt = 1
            for d in ext.split("x"):
                cnt *= int(d)
            if f"%{name}" == ARENA or fills_as_args:
                c.args.append({"name": name, "path": None, "cnt": cnt,
                               "elem": elem, "kind": "fill"})
                c.arg_of[name] = len(c.args) - 1
            else:
                c.emit_fill(name, cnt, elem)
            continue
        m = LIT_I_RE.match(ln)
        if m:
            c.lines.append(
                f"  %{m.group(1)} = index.constant {m.group(2)} : index")
            continue
        m = LIT_S_RE.match(ln)
        if m:
            c.lines.append(
                f"  %{m.group(1)} = scalar.constant {m.group(2)} : i{m.group(3)}")
            continue
        m = READ_RE.match(ln)
        if m:
            name, path, cnt, elem = (m.group(1), m.group(2),
                                     int(m.group(3)), m.group(4))
            c.args.append({"name": name, "path": path, "cnt": cnt,
                           "elem": elem, "kind": "read"})
            c.arg_of[name] = len(c.args) - 1
            continue
        m = VIEW_RE.match(ln)
        if m:
            c.emit_view(m.group(1), m.group(2), int(m.group(3)),
                        int(m.group(6)), m.group(7))
            continue
        m = WRITE_RE.match(ln)
        if m:
            c.emit_cap(m.group(1), int(m.group(3)), m.group(4), m.group(2))
            continue
        if s.startswith("check.return"):
            continue
        m = LAUNCH_RE.match(ln)
        if m:
            k, tpl, args_, tt, at = m.groups()
            c.kernels.add(k)
            vals = [a.strip() for a in args_.split(",")]
            types = [t.strip() for t in at.split(",")]
            assert len(vals) == len(types), (vals, types)
            newtypes = []
            for v, t in zip(vals, types):
                base = v.lstrip("%")
                if base in c.arg_of:
                    nt = "buffer"
                elif base in c.fills:
                    _, cnt, elem = c.fills[base]
                    nt = f"view<{cnt}x{elem}>"
                elif base in c.views:
                    _, _, cnt, elem = c.views[base]
                    nt = f"view<{cnt}x{elem}>"
                else:
                    nt = t
                newtypes.append(nt)
            tpls = f"[{tpl}]" if tpl is not None else ""
            c.lines.append(
                f"  kernel.launch @{k}{tpls}({args_}) : "
                f"[{tt}]({', '.join(newtypes)})")
            continue
        raise RuntimeError(f"unhandled case line: {ln!r}")

    pool_bytes = align_up(c.pool_off, 32768)  # multiple of 8192 words: the
    # memset's last workgroup chunk never straddles the pool end
    cap_bytes = align_up(c.cap_off)
    pool_words = pool_bytes // 4

    arglist = ", ".join(f"%{a['name']}: buffer" for a in c.args)
    if not no_capbuf:
        arglist += ", %capbuf: buffer"

    out = []
    out.extend(header)
    if not fills_as_args:
        out.append(HELPERS)
    out.append(f"command.def @{cmd}() launch({arglist}) {{")
    out.append(f"  %off0 = index.constant 0 : offset")
    if pool_bytes and not fills_as_args:
        out.append(f"  %nw = index.constant {pool_words} : index")
        out.append(f"  kernel.launch @nq_memset[%nw](%nw, %pool, %off0) : "
                   f"[index](index, buffer, offset)")
    out.extend(c.lines)
    out.append("  command.return")
    out.append("}")

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{cmd}.loom"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    ci2 = next(i for i, l in enumerate(out)
               if l.startswith(f"command.def @{cmd}"))
    with open(os.path.join(outdir, f"{cmd}.cmd"), "w") as fh:
        fh.write("\n".join(out[ci2:]) + "\n")
    meta = {
        "cmd": cmd,
        "args": c.args,
        "pool_bytes": pool_bytes,
        "cap_bytes": cap_bytes,
        "fills": {k: {"off": v[0], "cnt": v[1], "elem": v[2]}
                  for k, v in c.fills.items()},
        "views": {k: {"src": v[0], "off": v[1], "cnt": v[2], "elem": v[3]}
                  for k, v in c.views.items()},
        "caps": c.caps,
        "walk_launches": len([l for l in c.lines
                              if l.strip().startswith("kernel.launch @")
                              and "@nq_" not in l]),
    }
    with open(os.path.join(outdir, f"{cmd}.meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[case_to_command] @{cmd}: {meta['walk_launches']} walk launches, "
          f"{c.cap_n} captures, pool {pool_bytes:,} B, capbuf {cap_bytes:,} B, "
          f"{len(c.args)} launch args")


if __name__ == "__main__":
    main()
