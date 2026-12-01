#!/usr/bin/env python3
"""Build an Inkling -seq (sequence + logits capture) package from a card package.

Phase 0 KL measurement: package-only changes that let an UNMODIFIED loom-serve
0.3.0 stream the softcapped f32 logits row of every teacher-forced position
through the /v1/sequences capture channel (residual byte ranges -> base64).

Changes (all gated behind card config llm.capture_logits, default false):
  llm.loom     config.defs @llm.capture_logits / @llm.capture_tail; new kernel
               g_logits_capture (clone of g_logits_export; destination = residual
               capture tail, padding columns 200058..200063 written as -inf);
               launch in @llm_advance after g_head_select.
  storage.loom config.decl @llm.capture_logits; slot 0 extended by
               min(span_capacity, rows) x 800256 B after the feedback region.
  prepare.loom config.decls + "llm.capture_tail" key; per-stage
               llm.logit_slots (= min(spans, rows)) and llm.capture_tail
               (= max(maximum*36864, span_capacity*4)) under the capability.
  control.loom config.decl @llm.capture_logits; @capture_epoch returns one
               (span, tail + span*800256, 800256) residual triple per span;
               @plain_encode_epoch arms device-packet flags bit 0 (SELECT) and
               top_k bit 30 (logits wanted) so the head + capture kernels run
               for every span (host plan flags stay 0, so publish/progress are
               unchanged); new @prepare_request validates token IDs (< 200058)
               and derives options (required by the sequence service ABI).
  service.loom @sequence_prepare_request_v1 forwarding root (the only sequence
               role missing from the card service wrapper).
  model.json   "sequence" service (kind sequence, v1) + variant (no tokenizer,
               llm.capture_logits true) + preset.

Usage: kl-patch-seq.py SRC_PKG DST_PKG
"""
import json
import os
import shutil
import sys

VOCAB = 200058
ROW_BYTES = 800256          # 200064 f32
NEG_INF_BITS = -2140913664  # 0xFF800000 as i32


def patch(path, hunks):
    with open(path, "r") as f:
        text = f.read()
    for i, (old, new) in enumerate(hunks):
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{path}: hunk {i} anchor occurs {n}x (want 1)")
        text = text.replace(old, new)
    with open(path, "w") as f:
        f.write(text)
    print(f"  patched {path} ({len(hunks)} hunks)")


def llm_hunks():
    h1_old = (
        "// Rows of the logits region this stage may write (prepare.loom: min(spans, rows) under llm.logits).\n"
        "config.def @llm.logit_slots = 0 : index\n"
    )
    h1_new = h1_old + (
        "\n"
        "// Load-time capability (card config llm.capture_logits, default off): export the teacher-forced\n"
        "// logits row of every selected span into the residual capture tail (g_logits_capture; Phase 0 KL).\n"
        "config.def @llm.capture_logits = false : i1\n"
        "\n"
        "// Base byte offset of the capture tail in the residual (prepare.loom: the feedback-region size;\n"
        "// storage.loom appends min(span_capacity, rows) x 800256 B after it under llm.capture_logits).\n"
        "config.def @llm.capture_tail = 0 : index\n"
    )

    h2_old = (
        "      %region = index.constant 32768 : offset\n"
        "      %out_view = buffer.view %outputs[%region] : buffer -> view<[%spans]x200064xf32>\n"
        "      view.store %value, %out_view[%span, %column] : f32, view<[%spans]x200064xf32>\n"
        "    }\n"
        "  }\n"
        "  kernel.return\n"
        "}\n"
    )
    h2_new = h2_old + (
        "\n"
        "// Phase 0 capture: softcapped f32 logits row of each selected span into the residual capture\n"
        "// tail (row i at llm.capture_tail + i * 800256). Padding columns 200058..200063 are written as\n"
        "// -inf so host-side softmaxes can ignore them; in-vocabulary values use the same softcap the\n"
        "// sampler applies, so the row is the model's own distribution (argmax == greedy token).\n"
        "kernel.def export(\"g_logits_capture\") @g_logits_capture(%spans: index) {\n"
        "  %c1 = index.constant 1 : index\n"
        "  %chunks = index.constant 1563 : index\n"
        "  %c128 = index.constant 128 : index\n"
        "  kernel.launch.config workgroups(%spans, %chunks, %c1) workgroup_size(%c128, %c1, %c1) : index\n"
        "} launch(%spans_arg: index, %slots: index, %tail: index, %metadata: buffer, %logits: buffer, %features: buffer) {\n"
        "  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index\n"
        "  %span_id = kernel.workgroup.id<x> : index\n"
        "  %span = index.assume %span_id [lt(%span_id, %spans)] : index\n"
        "  %chunk_id = kernel.workgroup.id<y> : index\n"
        "  %chunk = index.assume %chunk_id [range(%chunk_id, 0, 1562)] : index\n"
        "  %lane_id = kernel.workitem.id<x> : index\n"
        "  %lane = index.assume %lane_id [range(%lane_id, 0, 127)] : index\n"
        "  %zero = index.constant 0 : offset\n"
        "  %c16 = index.constant 16 : offset\n"
        "  %c128 = index.constant 128 : index\n"
        f"  %vocab = index.constant {VOCAB} : index\n"
        f"  %row = index.constant {ROW_BYTES} : index\n"
        "  %c0_i32 = scalar.constant 0 : i32\n"
        "  %c1_i32 = scalar.constant 1 : i32\n"
        "  %flag = scalar.constant 1073741824 : i32\n"
        f"  %neg_inf_bits = scalar.constant {NEG_INF_BITS} : i32\n"
        "  %neg_inf = scalar.bitcast %neg_inf_bits : i32 to f32\n"
        "  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>\n"
        "  %count32 = view.load %header[0] : view<4xi32> -> i32\n"
        "  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32\n"
        "  %count = index.cast %count_bound : i32 to index\n"
        "  %live_span = index.cmp ult, %span, %count : index\n"
        "  scf.if %live_span {\n"
        "    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>\n"
        "    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32\n"
        "    %bits = scalar.andi %flags, %c1_i32 : i32\n"
        "    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32\n"
        "    %top_k = view.load %packets[%span, 7] : view<[%spans]x9xi32> -> i32\n"
        "    %wanted_bits = scalar.andi %top_k, %flag : i32\n"
        "    %wanted = scalar.cmpi ne, %wanted_bits, %c0_i32 : i32\n"
        "    %wanted_row = scalar.andi %selected, %wanted : i1\n"
        "    %has_slot = index.cmp ult, %span, %slots : index\n"
        "    %capture = scalar.andi %wanted_row, %has_slot : i1\n"
        "    scf.if %capture {\n"
        "      %base = index.mul %chunk, %c128 : index\n"
        "      %column = index.add %base, %lane : index\n"
        "      %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x200064xf32>\n"
        "      %x = view.load %logit_view[%span, %column] : view<[%spans]x200064xf32> -> f32\n"
        "      %sc_k = scalar.constant 0.03333333333333333 : f32\n"
        "      %sc_y = scalar.mulf %x, %sc_k : f32\n"
        "      %sc_y2 = scalar.addf %sc_y, %sc_y : f32\n"
        "      %sc_e = scalar.expf<afn> %sc_y2 : f32\n"
        "      %sc_one = scalar.constant 1.0 : f32\n"
        "      %sc_two = scalar.constant 2.0 : f32\n"
        "      %sc_d = scalar.addf %sc_e, %sc_one : f32\n"
        "      %sc_q = scalar.divf %sc_two, %sc_d : f32\n"
        "      %sc_t = scalar.subf %sc_one, %sc_q : f32\n"
        "      %sc_cap = scalar.constant 30.0 : f32\n"
        "      %sc_v = scalar.mulf %sc_t, %sc_cap : f32\n"
        "      %in_vocab = index.cmp ult, %column, %vocab : index\n"
        "      %value = scf.select %in_vocab, %sc_v, %neg_inf : f32\n"
        "      %row_base = index.mul %span, %row : index\n"
        "      %at_i = index.add %tail, %row_base : index\n"
        "      %at = index.cast %at_i : index to offset\n"
        "      %out_view = buffer.view %features[%at] : buffer -> view<200064xf32>\n"
        "      view.store %value, %out_view[%column] : f32, view<200064xf32>\n"
        "    }\n"
        "  }\n"
        "  kernel.return\n"
        "}\n"
    )

    h3_old = (
        "  %logits_on = config.get @llm.logits : i1\n"
        "  scf.if %logits_on {\n"
        "    %logit_slots = config.get @llm.logit_slots : index\n"
        "    kernel.launch @g_logits_export[%spans](%spans, %logit_slots, %metadata, %logits, %outputs) : [index](index, index, buffer, buffer, buffer)\n"
        "  }\n"
        "  command.return\n"
        "}\n"
    )
    h3_new = (
        "  %logits_on = config.get @llm.logits : i1\n"
        "  scf.if %logits_on {\n"
        "    %logit_slots = config.get @llm.logit_slots : index\n"
        "    kernel.launch @g_logits_export[%spans](%spans, %logit_slots, %metadata, %logits, %outputs) : [index](index, index, buffer, buffer, buffer)\n"
        "  }\n"
        "  // Phase 0 capture: same selected/wanted gate as g_logits_export, destination the residual tail.\n"
        "  %capture_on = config.get @llm.capture_logits : i1\n"
        "  scf.if %capture_on {\n"
        "    %capture_slots = config.get @llm.logit_slots : index\n"
        "    %capture_tail = config.get @llm.capture_tail : index\n"
        "    kernel.launch @g_logits_capture[%spans](%spans, %capture_slots, %capture_tail, %metadata, %logits, %features) : [index](index, index, index, buffer, buffer, buffer)\n"
        "  }\n"
        "  command.return\n"
        "}\n"
    )
    return [(h1_old, h1_new), (h2_old, h2_new), (h3_old, h3_new)]


def storage_hunks():
    h1_old = (
        "// logits:begin\n"
        "// A declaration: the one definition (default false) is in llm.loom; a second config.def of the key links ambiguously (LINK/MATERIALIZE).\n"
        "config.decl @llm.logits : i1\n"
        "// logits:end\n"
    )
    h1_new = (
        "// logits:begin\n"
        "// A declaration: the one definition (default false) is in llm.loom; a second config.def of the key links ambiguously (LINK/MATERIALIZE).\n"
        "config.decl @llm.logits : i1\n"
        "// logits:end\n"
        "// capture:begin\n"
        "config.decl @llm.capture_logits : i1\n"
        "// capture:end\n"
    )

    h2_old = (
        "  func.call @allocation(%allocations, %c0, %feedback_bytes, %c0_i64) : (buffer, index, i64, i64)\n"
    )
    h2_new = (
        "  // capture:begin\n"
        "  // llm.capture_logits: extend slot 0 past the feedback region by min(span_capacity, rows)\n"
        "  // capture rows (200064 f32 = 800256 B each). The tail starts at feedback_bytes — after every\n"
        "  // byte the hidden-row kernels write — so no other state overlaps it; g_logits_capture lands the\n"
        "  // rows there and @capture_epoch's residual triples name them for the sequence stream.\n"
        "  %capture_cfg = config.get @llm.capture_logits : i1\n"
        "  scf.if %capture_cfg {\n"
        f"    %capture_row = scalar.constant {ROW_BYTES} : i64\n"
        "    %capture_slots = scalar.minui %span_capacity, %bounded_rows : i64\n"
        "    %capture_bytes = scalar.muli %capture_slots, %capture_row : i64\n"
        "    %slot0_total = scalar.addi %feedback_bytes, %capture_bytes : i64\n"
        "    func.call @allocation(%allocations, %c0, %slot0_total, %c0_i64) : (buffer, index, i64, i64)\n"
        "  } else {\n"
        "    func.call @allocation(%allocations, %c0, %feedback_bytes, %c0_i64) : (buffer, index, i64, i64)\n"
        "  }\n"
        "  // capture:end\n"
    )
    return [(h1_old, h1_new), (h2_old, h2_new)]


def prepare_hunks():
    h1_old = (
        "// logits:begin\n"
        "// A declaration: the one definition (default false) is in llm.loom; a second config.def of the key links ambiguously (LINK/MATERIALIZE).\n"
        "config.decl @llm.logits : i1\n"
        "// logits:end\n"
    )
    h1_new = (
        "// logits:begin\n"
        "// A declaration: the one definition (default false) is in llm.loom; a second config.def of the key links ambiguously (LINK/MATERIALIZE).\n"
        "config.decl @llm.logits : i1\n"
        "// logits:end\n"
        "// capture:begin\n"
        "config.decl @llm.capture_logits : i1\n"
        "config.decl @llm.capture_tail : index\n"
        "// capture:end\n"
    )

    h2_old = (
        'global.rodata.def @logit_slots_key = bytes("6c6c6d2e6c6f6769745f736c6f7473")\n'
    )
    h2_new = h2_old + (
        "// capture:begin\n"
        '// "llm.capture_tail": base offset of the capture tail in the residual (set per stage under llm.capture_logits).\n'
        'global.rodata.def @capture_tail_key = bytes("6c6c6d2e636170747572655f7461696c")\n'
        "// capture:end\n"
    )

    h3_old = (
        "  // logits:begin\n"
        "  %logits_cfg = config.get @llm.logits : i1\n"
        "  %logit_slots_key = global.load @logit_slots_key : buffer\n"
        "  // logits:end\n"
    )
    h3_new = h3_old + (
        "  // capture:begin\n"
        "  %capture_cfg = config.get @llm.capture_logits : i1\n"
        "  %capture_tail_key = global.load @capture_tail_key : buffer\n"
        "  // capture:end\n"
    )

    h4_old = (
        "    // logits:begin\n"
        "    scf.if %logits_cfg {\n"
        "      %logit_slots = scalar.minsi %spans, %rows : i64\n"
        "      func.call @config_i64(%stage, %logit_slots_key, %logit_slots) : (i32, buffer, i64)\n"
        "    }\n"
        "    // logits:end\n"
    )
    h4_new = h4_old + (
        "    // capture:begin\n"
        "    scf.if %capture_cfg {\n"
        "      %capture_slots = scalar.minsi %spans, %rows : i64\n"
        "      func.call @config_i64(%stage, %logit_slots_key, %capture_slots) : (i32, buffer, i64)\n"
        "    }\n"
        "    // capture:end\n"
    )

    h5_old = (
        "  view.store %pins, %layout[4] : i64, view<5xi64>\n"
        "  %stage_count32 = index.cast %count : index to i32\n"
    )
    h5_new = (
        "  view.store %pins, %layout[4] : i64, view<5xi64>\n"
        "  // capture:begin\n"
        "  // llm.capture_logits: every target stage gets the capture tail base — the feedback-region size\n"
        "  // (max(maximum x 36864, span_capacity x 4)), where storage.loom starts the appended rows.\n"
        "  scf.if %capture_cfg {\n"
        "    %hidden_row_b = scalar.constant 36864 : i64\n"
        "    %resid_b = scalar.muli %maximum, %hidden_row_b : i64\n"
        "    %c4_b = scalar.constant 4 : i64\n"
        "    %floor_b = scalar.muli %span_capacity, %c4_b : i64\n"
        "    %tail_b = scalar.maxui %resid_b, %floor_b : i64\n"
        "    scf.for %j = [%c0 to %count step %c1] {\n"
        "      %stage_j = view.load %stage_view[%j] : view<[%count]xi32> -> i32\n"
        "      func.call @config_i64(%stage_j, %capture_tail_key, %tail_b) : (i32, buffer, i64)\n"
        "    }\n"
        "  }\n"
        "  // capture:end\n"
        "  %stage_count32 = index.cast %count : index to i32\n"
    )
    return [(h1_old, h1_new), (h2_old, h2_new), (h3_old, h3_new), (h4_old, h4_new), (h5_old, h5_new)]


CAPTURE_EPOCH_NEW = f'''func.def public @capture_epoch(%state: buffer, %shape: i32, %count: i32, %plan: buffer) -> (buffer) {{
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %bounded = scalar.assume %count [range(%count, 1, 2147483647)] : i32
  %spans = index.cast %bounded : i32 to index
  %count64 = scalar.extui %bounded : i32 to i64
  // capture:begin
  // llm.capture_logits: one residual range per span — the captured logits row
  // (200064 f32 = 800256 B) in the capture tail storage.loom appended after the
  // feedback region. The tail base is max(maximum x 36864, span_capacity x 4),
  // the layout recipe words 0-1 in %state (prepare.loom).
  %capture_cfg = config.get @llm.capture_logits : i1
  %result = scf.if %capture_cfg -> (buffer) {{
    %row_bytes = scalar.constant {ROW_BYTES} : i64
    %hidden_row = scalar.constant 36864 : i64
    %c4 = scalar.constant 4 : i64
    %layout_origin = index.constant 88 : offset
    %layout = buffer.view %state[%layout_origin] : buffer -> view<2xi64>
    %maximum = view.load %layout[0] : view<2xi64> -> i64
    %span_capacity = view.load %layout[1] : view<2xi64> -> i64
    %resid = scalar.muli %maximum, %hidden_row : i64
    %floor = scalar.muli %span_capacity, %c4 : i64
    %tail = scalar.maxui %resid, %floor : i64
    %triple_bytes = scalar.constant 24 : i64
    %capture_bytes = scalar.muli %count64, %triple_bytes : i64
    %capture_length = index.cast %capture_bytes : i64 to offset
    %capture_storage = buffer.alloca<private> align(8) %capture_length : buffer
    %capture_records = buffer.view %capture_storage[%origin] : buffer -> view<[%spans]x3xi64>
    scf.for %i = [%c0 to %spans step %c1] {{
      %span64 = index.cast %i : index to i64
      %row_at = scalar.muli %span64, %row_bytes : i64
      %row_offset = scalar.addi %tail, %row_at : i64
      view.store %span64, %capture_records[%i, 0] : i64, view<[%spans]x3xi64>
      view.store %row_offset, %capture_records[%i, 1] : i64, view<[%spans]x3xi64>
      view.store %row_bytes, %capture_records[%i, 2] : i64, view<[%spans]x3xi64>
    }}
    scf.yield %capture_storage : buffer
  }} else {{
    %record_bytes = scalar.constant 48 : i64
    %bytes64 = scalar.muli %count64, %record_bytes : i64
    %bounded_bytes = scalar.assume %bytes64 [range(%bytes64, 48, 103079215056)] : i64
    %length = index.cast %bounded_bytes : i64 to offset
    %storage = buffer.alloca<private> align(8) %length : buffer
    %records = buffer.view %storage[%origin] : buffer -> view<[%spans]x2x3xi64>
    %half = scalar.constant 2 : i64
    %word = scalar.constant 4 : i64
    scf.for %i = [%c0 to %spans step %c1] {{
      %span = index.cast %i : index to i64
      %low = scalar.muli %span, %word : i64
      %high = scalar.addi %low, %half : i64
      view.store %span, %records[%i, 0, 0] : i64, view<[%spans]x2x3xi64>
      view.store %high, %records[%i, 0, 1] : i64, view<[%spans]x2x3xi64>
      view.store %half, %records[%i, 0, 2] : i64, view<[%spans]x2x3xi64>
      view.store %span, %records[%i, 1, 0] : i64, view<[%spans]x2x3xi64>
      view.store %low, %records[%i, 1, 1] : i64, view<[%spans]x2x3xi64>
      view.store %half, %records[%i, 1, 2] : i64, view<[%spans]x2x3xi64>
    }}
    scf.yield %storage : buffer
  }}
  // capture:end
  func.return %result : buffer
}}
'''

CAPTURE_EPOCH_OLD = '''func.def public @capture_epoch(%state: buffer, %shape: i32, %count: i32, %plan: buffer) -> (buffer) {
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %bounded = scalar.assume %count [range(%count, 1, 2147483647)] : i32
  %spans = index.cast %bounded : i32 to index
  %count64 = scalar.extui %bounded : i32 to i64
  %record_bytes = scalar.constant 48 : i64
  %bytes64 = scalar.muli %count64, %record_bytes : i64
  %bounded_bytes = scalar.assume %bytes64 [range(%bytes64, 48, 103079215056)] : i64
  %length = index.cast %bounded_bytes : i64 to offset
  %storage = buffer.alloca<private> align(8) %length : buffer
  %records = buffer.view %storage[%origin] : buffer -> view<[%spans]x2x3xi64>
  %half = scalar.constant 2 : i64
  %word = scalar.constant 4 : i64
  scf.for %i = [%c0 to %spans step %c1] {
    %span = index.cast %i : index to i64
    %low = scalar.muli %span, %word : i64
    %high = scalar.addi %low, %half : i64
    view.store %span, %records[%i, 0, 0] : i64, view<[%spans]x2x3xi64>
    view.store %high, %records[%i, 0, 1] : i64, view<[%spans]x2x3xi64>
    view.store %half, %records[%i, 0, 2] : i64, view<[%spans]x2x3xi64>
    view.store %span, %records[%i, 1, 0] : i64, view<[%spans]x2x3xi64>
    view.store %low, %records[%i, 1, 1] : i64, view<[%spans]x2x3xi64>
    view.store %half, %records[%i, 1, 2] : i64, view<[%spans]x2x3xi64>
  }
  func.return %storage : buffer
}
'''


def control_hunks():
    h1_old = 'func.decl import("input") @require(%condition: i32, %diagnostic: buffer)\n'
    h1_new = (
        "// capture:begin\n"
        "// The one definition (default false) is in llm.loom; Phase 0 teacher-forced logit capture.\n"
        "config.decl @llm.capture_logits : i1\n"
        "// capture:end\n"
        "\n" + h1_old
    )

    h3_old = (
        "    } else {\n"
        "      view.store %c0, %packet[2] : i32, view<9xi32>\n"
        "    }\n"
        "  }\n"
        "  %media_count = scalar.addi %first_media_count, %next_media_count : i32\n"
    )
    h3_new = (
        "    } else {\n"
        "      view.store %c0, %packet[2] : i32, view<9xi32>\n"
        "    }\n"
        "  }\n"
        "  %media_count = scalar.addi %first_media_count, %next_media_count : i32\n"
    )

    h5_old = (
        "  view.store %input_length, %transfers[1, 4] : i64, view<2x5xi64>\n"
        "  func.return %count, %state, %transfer_begin, %transfer_length : i32, buffer, i64, i64\n"
        "}\n"
    )
    h5_new = (
        "  view.store %input_length, %transfers[1, 4] : i64, view<2x5xi64>\n"
        "  // capture:begin\n"
        "  // llm.capture_logits: after the host-plan device flag writes above, arm bit 0 of the\n"
        "  // SELECT flag (packet field 6) and the logits \"wanted\" bit (top_k field 7, bit 30) in\n"
        "  // every span's device packet so g_head_mv_*, g_head_select, and g_logits_capture run for\n"
        "  // every span (sequence spans carry no SELECT bit). The host plan keeps flags 0, so\n"
        "  // @plain_publish_epoch derives progress from the plan (credit 0 -> zero outputs) and the\n"
        "  // armed device results are simply ignored host-side.\n"
        "  %capture_cfg = config.get @llm.capture_logits : i1\n"
        "  scf.if %capture_cfg {\n"
        "    %armed_one = scalar.constant 1 : i32\n"
        "    %wanted_bit = scalar.constant 1073741824 : i32\n"
        "    %packet_stride = index.constant 36 : offset\n"
        "    scf.for %a = [%c0 to %spans step %c1] {\n"
        "      %armed_at = index.scale %a, %packet_stride : index, offset -> offset\n"
        "      %armed_packet_at = index.add %header_bytes, %armed_at : offset\n"
        "      %armed_packet = buffer.view %metadata[%armed_packet_at] : buffer -> view<9xi32>\n"
        "      %armed_flags = view.load %armed_packet[6] : view<9xi32> -> i32\n"
        "      %armed_bits = scalar.ori %armed_flags, %armed_one : i32\n"
        "      view.store %armed_bits, %armed_packet[6] : i32, view<9xi32>\n"
        "      %armed_top_k = view.load %armed_packet[7] : view<9xi32> -> i32\n"
        "      %armed_wanted = scalar.ori %armed_top_k, %wanted_bit : i32\n"
        "      view.store %armed_wanted, %armed_packet[7] : i32, view<9xi32>\n"
        "    }\n"
        "  }\n"
        "  // capture:end\n"
        "  func.return %count, %state, %transfer_begin, %transfer_length : i32, buffer, i64, i64\n"
        "}\n"
    )

    h4_old = (
        "  func.return %record : buffer\n"
        "}\n"
        "\n"
        "// Sampling records follow the 640-byte control header, one per resident row.\n"
        "func.def public @bind_request(%state: buffer, %row: i32, %options: buffer) {\n"
    )
    h4_new = (
        "  func.return %record : buffer\n"
        "}\n"
        "\n"
        "// Sequence append: validate the raw token IDs against the model vocabulary\n"
        f"// ({VOCAB}; head weights are padded to 200064 and the padding is not a valid ID),\n"
        "// then derive the request options from the request body.\n"
        "func.def public @prepare_request(%defaults: buffer, %request: buffer, %nonce: i64, %tokens: buffer) -> (buffer) {\n"
        "  %origin = index.constant 0 : offset\n"
        "  %length = buffer.length %tokens\n"
        "  %size = index.cast %length : offset to index\n"
        "  %stride = index.constant 4 : index\n"
        "  %count = index.div %size, %stride : index\n"
        "  %values = buffer.view %tokens[%origin] : buffer -> view<[%count]xi32>\n"
        "  %begin = index.constant 0 : index\n"
        "  %step = index.constant 1 : index\n"
        f"  %vocabulary = scalar.constant {VOCAB} : i32\n"
        "  %failure = scalar.constant 0 : i32\n"
        "  scf.for %i = [%begin to %count step %step] {\n"
        "    %token = view.load %values[%i] : view<[%count]xi32> -> i32\n"
        "    %invalid = scalar.cmpi uge, %token, %vocabulary : i32\n"
        "    scf.if %invalid {\n"
        '      %error = buffer.constant utf8("sequence token ID is outside the vocabulary") : buffer\n'
        "      func.call @require(%failure, %error) : (i32, buffer)\n"
        "    }\n"
        "  }\n"
        "  %options = func.call @request_options(%defaults, %request, %nonce) : (buffer, buffer, i64) -> (buffer)\n"
        "  func.return %options : buffer\n"
        "}\n"
        "\n"
        "// Sampling records follow the 640-byte control header, one per resident row.\n"
        "func.def public @bind_request(%state: buffer, %row: i32, %options: buffer) {\n"
    )
    return [
        (h1_old, h1_new),
        (CAPTURE_EPOCH_OLD, CAPTURE_EPOCH_NEW),
        (h3_old, h3_new),
        (h4_old, h4_new),
        (h5_old, h5_new),
    ]


def service_hunks():
    h_old = (
        "func.def public @sequence_request_options_v1(%defaults: buffer, %request: buffer, %nonce: i64) -> (buffer) {\n"
        "  %result_0 = func.call @request_options(%defaults, %request, %nonce) : (buffer, buffer, i64) -> (buffer)\n"
        "  func.return %result_0 : buffer\n"
        "}\n"
    )
    h_new = h_old + (
        "\n"
        "func.decl @prepare_request(%defaults: buffer, %request: buffer, %nonce: i64, %tokens: buffer) -> (buffer)\n"
        "\n"
        "func.def public @sequence_prepare_request_v1(%defaults: buffer, %request: buffer, %nonce: i64, %tokens: buffer) -> (buffer) {\n"
        "  %result_0 = func.call @prepare_request(%defaults, %request, %nonce, %tokens) : (buffer, buffer, i64, buffer) -> (buffer)\n"
        "  func.return %result_0 : buffer\n"
        "}\n"
    )
    return [(h_old, h_new)]


def model_json(path, name):
    with open(path) as f:
        m = json.load(f)
    m["services"]["sequence"] = {"kind": "sequence", "version": 1}
    chat = m["variants"]["gguf"]["services"]["chat"]
    m["variants"]["gguf"]["services"]["sequence"] = {
        "programs": ["source"],
        "config": {
            "llm.card": True,
            "llm.logits": False,
            "llm.capture_logits": True,
        },
        "parameters": chat["parameters"],
    }
    m["presets"]["sequence"] = {
        "service": "sequence",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 4,
            "context_capacity": 8192,
            "prefill_capacity": 512,
        },
    }
    with open(path, "w") as f:
        json.dump(m, f, indent=2)
        f.write("\n")
    print(f"  updated {path} (model {name})")


def copy_package(src, dst):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists; refusing to overwrite")
    os.makedirs(dst, exist_ok=True)
    print(f"copying {src} -> {dst} (large files hardlinked)")
    for entry in sorted(os.listdir(src)):
        s, d = os.path.join(src, entry), os.path.join(dst, entry)
        if os.path.isdir(s):
            os.makedirs(d, exist_ok=True)
            for sub in os.listdir(s):
                ss, dd = os.path.join(s, sub), os.path.join(d, sub)
                if os.path.getsize(ss) > 100 * 1024 * 1024:
                    os.link(ss, dd)
                    print(f"  hardlink {entry}/{sub}")
                else:
                    shutil.copy2(ss, dd)
        elif os.path.getsize(s) > 100 * 1024 * 1024:
            os.link(s, d)
            print(f"  hardlink {entry}")
        else:
            shutil.copy2(s, d)


def build_arm(src, dst, llm_override=None):
    """Copy src package -> dst, optionally replace program/llm.loom with a
    program under test, then apply the capture patch and write model.json.

    Fail-closed: every hunk anchor must occur exactly once in the program it
    patches (patch() enforces this); a missing input file or an existing dst
    aborts. Returns the dst path.
    """
    for f in ("llm.loom", "storage.loom", "prepare.loom", "control.loom",
              "service.loom"):
        p = os.path.join(src, "program", f)
        if not os.path.isfile(p):
            raise SystemExit(f"base package {src} missing program/{f}")
    if not os.path.isfile(os.path.join(src, "model.json")):
        raise SystemExit(f"base package {src} missing model.json")
    copy_package(src, dst)
    os.makedirs(os.path.join(dst, "program"), exist_ok=True)
    if llm_override is not None:
        if not os.path.isfile(llm_override):
            raise SystemExit(f"program under test not found: {llm_override}")
        target = os.path.join(dst, "program", "llm.loom")
        # Package files can be hardlinked (REPRODUCE.md trap): refuse to
        # overwrite a file that still shares an inode with the base package.
        if os.path.samefile(llm_override, target) or \
                os.stat(target).st_nlink > 1:
            raise SystemExit(f"{target} is hardlinked; refusing to overwrite")
        shutil.copyfile(llm_override, target)
        print(f"  program/llm.loom <- {llm_override} (sha256 {sha256_of_file(llm_override)[:12]})")
    print("patching programs")
    patch(os.path.join(dst, "program", "llm.loom"), llm_hunks())
    patch(os.path.join(dst, "program", "storage.loom"), storage_hunks())
    patch(os.path.join(dst, "program", "prepare.loom"), prepare_hunks())
    patch(os.path.join(dst, "program", "control.loom"), control_hunks())
    patch(os.path.join(dst, "program", "service.loom"), service_hunks())
    model_json(os.path.join(dst, "model.json"), os.path.basename(dst))
    return dst


def sha256_of_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ALL_HUNKS = {
    "llm.loom": llm_hunks(),
    "storage.loom": storage_hunks(),
    "prepare.loom": prepare_hunks(),
    "control.loom": control_hunks(),
    "service.loom": service_hunks(),
}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    build_arm(src, dst)


if __name__ == "__main__":
    main()
