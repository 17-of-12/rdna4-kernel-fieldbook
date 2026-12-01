# inkling (inkling-fp8-4x192k)
wall=206.6s tokens=12000 tok/s=58.1 finish=length

## reasoning
Let me analyze this Loom IR kernel carefully.

The kernel is a specialization for spans of length exactly 1 (one token per span). Let me go through it.

Constants:
- %c1 = 1, %cKH = 8, %cS = 64, %lanes = 96
- Launch: workgroups(%spans, %cKH, %cS), workgroup_size(%lanes, 1, 1)

So %spans workgroups on x, 8 on y (kh), 64 on z (sp). Each workgroup has 96 threads (lanes x=0..95?), wait workgroup_size is (%lanes, %c1, %c1) = (96, 1, 1). Hmm, but %lane is subgroup lane id with range 0..31. And %wave = subgroup id range 0..2 (so 0..2, i.e. 0 or 1? range(%wave_raw, 0, 2) — that's likely [0, 2), meaning 0 or 1, i.e. 2 subgroups). 96 threads = 3 subgroups of 32. Hmm, range(%wave_raw, 0, 2) might be [0,2] inclusive? Or [0,2)? Let me think. range(x, lo, hi) usually means lo <= x < hi. But with 96 threads and 32-wide subgroups, there are 3 subgroups (0,1,2). %hd = %kh * 3 + %wave, and range(%hd, 0, 23) — 3*8 = 24, so hd in [0, 24). So wave ∈ {0,1,2}, 3 subgroups. But %wave assume says range(%wave, 0, 2)... hmm, that would be ambiguous.

Wait, maybe range(%wave_raw, 0, 2) means 0 ≤ wave ≤ 2? That would be 3 values. Similarly %sp assume range(%sp, 0, 63) — 0..63 inclusive, that's 64 values, range(%sp_id, 0, 63). And %kh range(%kh_id, 0, 7) = 0..7 inclusive, 8 values. So range(x, lo, hi) appears to be inclusive of both ends! Check %layer: range(%layer_arg, 0, 7) — 0..7, 8 layers. %spans range 1..8192, tokens 1..8192. %blocks 1..131072. %pool 1..2147483584.

So range(x, lo, hi) = lo ≤ x ≤ hi inclusive.

%hd range(%hd, 0, 23): 0..23, 24 hidden dims. kh ∈ 0..7, wave ∈ 0..2 (3 values), hd = kh*3+wave ∈ 0..23. Good, consistent with inclusive range interpretation.

Now the key: the span has EXACTLY ONE token. Let's trace.

%active, %length, %start32, %row, %first = @g_gdn_span(%metadata, %spans, %span)

Length is the span length (number of tokens). The kernel is specialized for length=1. So %length == 1 always. Note %length is returned but never used in the body! Let's check: after the call, %length is not used anywhere. Right — searching the source, %length appears only in the call. So under the contract, %length == 1 but it's unused (dead value). Actually, is it provably dead? It's an SSA value that's never used — yes, %length is dead code (an unused result). Also %is_l0 = lane == 0.

The span's first token is %first. Under length=1:
- %tok_0 = %first + 0 (c0 = 0). So tok_0 = first.
- %pos_0 = %start + 0 = %start. Where %start is the first position of the span.

Wait, actually for a length-1 span, the span covers one token at positions [start, start + length)? Or [start, start+1)? The n_keys = pos_0 + 1 (n_keys_raw = pos_0 + c1). So the span covers position [start, start+1) = [start, start+1), i.e., 1 position: start. So keys are positions < pos_0 + 1, i.e., positions ≤ pos_0. That matches causal attention: query at position pos_0 (token is at position pos_0?), attending to positions 0..pos_0.

Hmm wait — actually what does "length" mean? A span of tokens. For decoder attention, span = one token. The metadata gives first token and start position. The kernel computes attention for this token over all keys up to its position. n_keys = pos_0 + 1 = number of keys (0..pos_0 inclusive). That matches.

Now the dead branches under length=1:

1. %active check: scf.if %active. Is %active always true under the length-1 contract? The metadata call returns %active — a bool indicating the span is active/valid. Under the contract, presumably active spans are length 1. Hmm. The contract says "spans of EXACTLY ONE token". Does that imply %active is always true? Possibly %active indicates the span is non-empty. If the span is length 1, it should be active. But is this provable from the kernel's own assumptions? The assumptions in the kernel don't state that %active is true. The metadata function @g_gdn_span is external; its behavior isn't specified in the source. Hmm.

The question says "Which branches or computations are PROVABLY DEAD under the length-1 contract, i.e. always true or always false regardless of input?"

So under the length-1 contract (span length exactly 1), what is always true/false?

- %length == 1: always true, but %length is never used, so no branch depends on it. However the dead computations: the general kernel handles up to 16 tokens per span. But this specialization already removed the token groups... wait, it says "the generic version handles up to 16 tokens per span; this version was produced by removing the token groups that are inactive when the span length is 1."

Hmm, but the source still contains the span-level computations that are general. Let me look for computations that are provably dead.

Let me look at the structure:

After %active check:
- %start_b, %start from %start32.
- %k_plane, %pos_bytes, %plane_stride.
- buffer views.
- %tok_0 = %first + 0 = %first. (tok_0_v = index.add %first, %c0 — provably equal to %first, constant-foldable.)
- %pos_0 = %start + 0 = %start.
- q load, r load.
- %n_keys = %pos_0 + 1.
- %nk_min = %pos_0 + 1 (same as n_keys!). Both are index.add %pos_0, %c1. So %nk_min == %n_keys always.
- %nk7 = %nk_min + 7.
- %s_need = %nk7 / 8 (integer div). 
- %s_eff = min(%s_need, 64).
- %sp_active = %sp < %s_eff.

Under length=1: pos_0 = start is the position of the single token. Max position? The range assume on %start: 0..1048575. n_keys ∈ 1..1048576. s_need = (pos_0 + 1 + 7)/8 = (pos_0+8)/8 = pos_0/8 + 1 (since pos_0+8 divisible by 8 when pos_0 divisible... no wait, integer division: (pos_0 + 8) / 8 = floor(pos_0/8) + 1 when pos_0 mod 8 != 0? Let's compute: (p+8)/8 = floor((p+8)/8). p=0: 1. p=7: 15/8 = 1. p=8: 16/8=2. p=9: 17/8 = 2. So s_need ≈ floor(p/8)+1.

The number of splits s_eff = min(s_need, 64). The kernel launches 64 workgroups in z (%sp ∈ 0..63). Sp is the split index. Spans... hmm, this is "split-span" attention: the span (one token) is split across 64 workgroups (sp dimension), each handling a chunk of the keys. Each workgroup computes partial (m, l, a) over its chunk and writes to pm/pl/po arrays. Then presumably a second kernel combines.

Now dead/redundant computations under length=1:

Key observation: the token loop was removed — %tok_0 = %first + 0, and all indexing is tok_0. The %c0 additions fold away. But are there branches that are always true/false?

%sp_active = sp < s_eff. s_eff depends on pos_0, which is data-dependent. Not provably constant. Not dead.

Hmm, wait. Let me re-read. Maybe the dead stuff relates to the single-token assumption: e.g., the general kernel had a per-token loop over up to 16 tokens; here it's been specialized so only tok_0 remains. But within the remaining code, is there anything that's trivially constant?

%tok_0_v = index.add %first, %c0 → equals %first. %pos_0_v = index.add %start, %c0 → equals %start. These fold.

%n_keys and %nk_min are identical (both pos_0 + 1). %nk7 = nk_min + 7.

Hmm, wait — why is nk_min computed separately from n_keys? Maybe in the generic version, the span could have up to 16 tokens, and n_keys was for the token... let me think about what the general code looked like. Probably the generic code had for each token j in 0..len-1: tok_j = first + j, pos_j = start + j, and per-token n_keys_j = pos_j + 1, etc. Here only j=0 remains. n_keys = pos_0 + 1 (number of keys for token 0). nk_min/nk7... hmm.

Actually let's think about nk_min. Maybe in the generic code, nk_min = start + length? Like the min position? Or maybe "n_keys_min" = number of keys for the first token? Hmm.

Actually, let me reconsider: maybe n_keys = pos_0 + 1 where pos_0 = start. But wait — is the span's position range [start, start+length)? For a length-1 span, start..start. The token at position start attends to 0..start, so n_keys = start+1. Yes.

Now, the chunk split: s_need = floor((nk_min + 7)/8)? Hmm, wait %nk7 = nk_min + 7, and s_need = nk7 / 8. So s_need = floor((n_keys + 7)/8). Why /8? Because... hmm, maybe each split handles 8 keys? No wait, s_eff is the number of splits... and then %chunk = ch1 / s_eff where ch1 = ch0 - 1, ch0 = n_keys + s_eff. Let's understand the split logic:

%ch0 = n_keys + s_eff
%ch1 = ch0 - 1 = n_keys + s_eff - 1
%chunk = ch1 / s_eff
%st0 = sp * chunk
%st_pos = min(st0, n_keys)
%en0 = st_pos + chunk
%en_pos = min(en0, n_keys)
%has_keys = st_pos < en_pos

So each workgroup handles a contiguous range of keys [st_pos, en_pos). Total keys = n_keys. Split into s_eff chunks of about chunk = floor((n_keys + s_eff - 1)/s_eff) keys each.

Hmm, this is the "split" (Flash-Decoding style) over the key range. s_eff = min(ceil(n_keys/8)... let me recompute: nk7 = n_keys + 7 (since nk_min = n_keys). s_need = nk7 / 8 = floor((n_keys+7)/8) = ceil(n_keys/8). Yes: number of 8-key blocks needed. But why 8? Hmm — maybe each "split" is meant to handle at least 8 keys? Or s_need is the number of 8-key-aligned blocks? Not sure. Anyway.

Now under length=1 contract: what is always true/false?

Hmm, wait. Let me reconsider the problem. The kernel is a specialisation for spans of EXACTLY ONE token. The generic version handles up to 16 tokens per span. "This version was produced by removing the token groups that are inactive when the span length is 1."

So the token groups (for tokens 1..15) were removed. What remains is the token-0 group. The dead stuff might be computations that are redundant because of length=1... 

Let me look more carefully. Is there anything else? Let's check the store section:

scf.if %is_l0 { store pm, pl } — %is_l0 = lane == 0. Not dead.

Wait — actually there's a subtle issue: %is_l0 = index.cmp eq, %lane, %c0. Lane 0 stores m and l. Fine.

Now, in the inner loops, the two branches %near_pg and %val_0... those depend on runtime data.

Hmm, so what is PROVABLY DEAD?

1. %length: dead SSA value (unused). Not a branch.

Wait, maybe I'm missing something. Let me re-read the inner loop.

In the near_pg branch (near pages): for each key in the page, check %val_0 = kp <= pos_0 (causal mask — key position ≤ query position). Since kp ∈ [lo_pos, hi_pos) and hi_pos ≤ en_pos ≤ n_keys = pos_0 + 1, kp ≤ pos_0 always! Because en_pos ≤ n_keys = pos_0 + 1, so kp ≤ en_pos - 1 ≤ pos_0. So %val_0 is ALWAYS TRUE! The causal mask branch `%val_0` is provably always true under the contract. Actually, is it? en_pos = min(en0, n_keys), n_keys = pos_0+1. So kp ≤ en_pos - 1 ≤ pos_0. And the key range processed is [lo_pos, hi_pos) where hi_pos ≤ en_pos. So kp ≤ pos_0 always. Yes! %val_0 = (kp <= pos_0) is always true. The "else" branch (yielding unchanged m, l, a) is dead.

But wait — does this hold for ALL pages, near and far? In the far branch, there's no val_0 check at all — all keys are processed unconditionally. Interesting. The near branch (near the query position) checks val_0. Since all keys are ≤ pos_0, val_0 is always true → the else branch is dead code (provably false), and the if-body is always executed.

2. The near_pg / far_pg split: %pg_past_p0 = hi_m1 > pos_0; %close_pg = min_dist < 1024 where min_dist = max(pos_0, hi_m1) - hi_m1 = (pos_0 - hi_m1 if hi_m1 < pos_0 else 0)... wait: p0_safe = max(pos_0, hi_m1); min_dist = p0_safe - hi_m1 = max(0, pos_0 - hi_m1). close_pg = min_dist < 1024. near_pg = pg_past_p0 OR close_pg.

pg_past_p0 = hi_m1 > pos_0. Since hi_pos ≤ en_pos ≤ pos_0 + 1, hi_m1 = hi_pos - 1 ≤ pos_0. So hi_m1 > pos_0 is FALSE always! pg_past_p0 is always false.

close_pg = (max(0, pos_0 - hi_m1) < 1024). hi_m1 = hi_pos - 1. pos_0 - hi_m1 = pos_0 - hi_pos + 1. This is data-dependent: it's < 1024 iff hi_pos > pos_0 - 1023 iff hi_pos ≥ pos_0 - 1022. Hmm, so close_pg is true for pages whose hi_pos is within 1024 of the query. Data-dependent, not provably constant. Hmm wait, but actually is it? pos_0 ranges from 0 to 1048575. hi_pos = min(p_base + 16, en_pos). Data-dependent. Not provable.

But pg_past_p0 is provably false — that's one dead condition. So near_pg = close_pg (the or with false simplifies to close_pg). The far branch (%not near_pg) still executes when close_pg is false (pages far from query). So far branch is NOT dead — it's taken for pages with hi_m1 <= pos_0 - 1024... wait let me redo.

near_pg = pg_past_p0 || close_pg. pg_past_p0 always false. So near_pg = close_pg = (min_dist < 1024) where min_dist = max(0, pos_0 - hi_m1)... hmm wait let me redo: p0_safe = max(pos_0, hi_m1); min_dist = p0_safe - hi_m1. If pos_0 >= hi_m1: min_dist = pos_0 - hi_m1. If pos_0 < hi_m1: min_dist = 0. So close_pg = (pos_0 - hi_m1 < 1024) when pos_0 >= hi_m1, and true (0 < 1024) when pos_0 < hi_m1. Since hi_m1 ≤ pos_0 always (from above), the second case doesn't happen... wait hi_m1 = hi_pos - 1, en_pos ≤ n_keys = pos_0 + 1, hi_pos ≤ en_pos, so hi_m1 ≤ pos_0. So pos_0 >= hi_m1 always. min_dist = pos_0 - hi_m1 ≥ 0. close_pg = pos_0 - hi_m1 < 1024.

For the last page (hi_pos = en_pos ≤ pos_0+1), hi_m1 ≥ en_pos - 16... data dependent. Not constant.

So the provably dead condition: pg_past_p0 is always false. Therefore near_pg = close_pg, and the OR folds. But the far branch is still reachable (pages entirely far from query where close_pg is false). Hmm, wait — actually is close_pg ALWAYS true? hi_m1 for the final page: en_pos = n_keys = pos_0 + 1 (last chunk may be smaller). hi_m1 = en_pos - 1 = pos_0 (if en_pos = pos_0 + 1). Then min_dist = 0 < 1024, close_pg true. But for other pages (earlier in the chunk), hi_m1 = min(p_base+16, en_pos) - 1. For a page far below the query, hi_m1 << pos_0, so min_dist large, close_pg false → far branch. So the far branch is live and important (most pages are far). Actually wait — hmm, is that right? Let me reconsider.

Actually wait, I need to reconsider what "near" and "far" mean. In the near branch, each key checks val_0 (kp ≤ pos_0) — the causal mask — and applies the relative bias rb_0 lookup (dist < 1024 → bias lookup). In the far branch, no mask and no bias: just q·k. So "near" = within 1024 positions of query (need relative bias + causal mask), "far" = beyond 1024 (no bias, no mask needed). The distance check: dist_0 = pos_0 - kp < 1024 → in_ext_0 → bias lookup. That's the per-key extended-attention... "EXT" = external? cEXT = 1024. Bias applies for keys within 1024 of the query.

Wait, but the causal mask: in the near branch, kp ≤ pos_0 is checked. But all processed keys satisfy kp ≤ pos_0 (since kp < hi_pos ≤ en_pos ≤ n_keys = pos_0 + 1). So the mask is always true → the else branch (yield unchanged) is dead. Good.

Hmm wait, but is en_pos ≤ n_keys always? en_pos = min(en0, n_keys). Yes. And st_pos = min(st0, n_keys). hi_pos = min(p_base+16, en_pos). So kp ∈ [lo_pos, hi_pos) ⊆ [0, en_pos) ⊆ [0, n_keys) = [0, pos_0+1). So kp ≤ pos_0 always. Yes, %val_0 always true.

3. What about %has_keys = st_pos < en_pos? st_pos = min(sp*chunk, n_keys); en_pos = min(st_pos + chunk, n_keys). If sp*chunk >= n_keys (split index beyond the keys), then st_pos = n_keys = en_pos → has_keys false → m=-inf, l=0, a=0. Is this reachable under length-1? s_eff = ceil(n_keys/8) (roughly). chunk = floor((n_keys + s_eff - 1)/s_eff). Hmm, st_pos = min(sp*chunk, n_keys). For sp < s_eff: st_pos = min(sp*chunk, n_keys). Is sp*chunk < n_keys always for sp < s_eff? chunk = floor((n_keys + s_eff - 1)/s_eff). Hmm.

Let's test: n_keys = 1 (single key, pos_0 = 0). s_need = floor((1+7)/8) = 1. s_eff = min(1, 64) = 1. chunk = floor((1 + 1 - 1)/1) = 1. st_pos = min(sp*1, 1). For sp=0: st_pos=0, en_pos=min(1,1)=1, has_keys = 0<1 true. For sp=1..63: sp_active = sp < s_eff = sp < 1 → false. So those splits don't enter the loop.

But wait — is s_eff always ≥ 1? s_need = floor((n_keys+7)/8) ≥ floor(8/8) = 1 since n_keys ≥ 1. So s_eff ≥ 1. And s_eff ≤ 64. Sp_active = sp < s_eff. Since sp ∈ 0..63 and s_eff ≤ 64, when s_eff = 64, all splits active. Data-dependent.

is has_keys always true when sp_active? chunk ≥ 1? Let's see: chunk = floor((n_keys + s_eff - 1)/s_eff). With n_keys ≥ 1 and s_eff ≥ 1: numerator ≥ 1, chunk ≥ 0. Could chunk be 0? If numerator < s_eff, i.e., n_keys + s_eff - 1 < s_eff → n_keys < 1 → impossible. So chunk ≥ 1? numerator = n_keys + s_eff - 1 ≥ 1 + s_eff - 1 = s_eff. floor(numerator/s_eff) ≥ 1. Yes chunk ≥ 1.

st_pos = min(sp*chunk, n_keys). For sp < s_eff: is sp*chunk < n_keys? Worst case: sp = s_eff - 1. st_pos_raw = (s_eff-1)*chunk. Hmm, we need (s_eff-1)*chunk < n_keys for has_keys true. Hmm, chunk = floor((n_keys + s_eff - 1)/s_eff). Let's just test some values.

n_keys = 1: s_eff = 1, chunk = floor(1/1) = 1. sp=0: st_pos=0 < 1 ✓.
n_keys = 2: s_need = floor(9/8) = 1. s_eff = 1. chunk = floor(2/1) = 2. sp=0: st_pos=0, en_pos=min(2,2)=2, has_keys true.
n_keys = 8: s_need = floor(15/8) = 1. s_eff = 1. chunk = 8. sp0: [0,8) ✓.
n_keys = 9: s_need = floor(16/8) = 2. s_eff = 2. chunk = floor((9+2-1)/2) = floor(10/2) = 5. sp0: st=0, en=5 ✓; sp1: st=5, en=min(10,9)=9 ✓ (5<9).
n_keys = 1048576 (max, pos_0 = 1048575): s_need = floor(1048583/8) = 131072 (1048583/8 = 131072.875? no: 8*131072 = 1048576. 1048583-1048576 = 7. So floor(1048583/8) = 131072). s_eff = min(131072, 64) = 64. chunk = floor((1048576+64-1)/64) = floor(1048639/64) = floor(16385.0...) Let me compute: 64*16384 = 1048576. 1048639 - 1048576 = 63. So 16384 + 63/64 → floor = 16384. chunk = 16384. sp=63: st_pos = min(63*16384, 1048576) = min(1032192, 1048576) = 1032192. en_pos = min(1032192+16384, 1048576) = min(1048576, 1048576) = 1048576. has_keys = 1032192 < 1048576 ✓. sp=0: [0, 16384) ✓.

Check worst case s_eff=64, smaller n_keys: n_keys = 64*1 = 64? s_need = floor(71/8) = 8. s_eff = 8. chunk = floor((64+7)/8) = floor(71/8) = 8. sp7: st = 56, en = min(64, 64) = 64. has_keys: 56 < 64 ✓. sp... all good. What about n_keys = 65: s_need = floor(72/8) = 9. s_eff = 9. chunk = floor((65+8)/9) = floor(73/9) = 8. sp8: st = 64, en = min(72, 65) = 65. has_keys: 64 < 65 ✓. n_keys = 66: s_need = floor(73/8) = 9. s_eff = 9. chunk = floor(73/9) = 8. sp8: st=64, en=min(72,66)=66 ✓. n_keys=67: s_need=floor(74/8)=9, s_eff=9, chunk=floor(75/9)=8, sp8: st=64,en=min(72,67)=67 ✓. n_keys=71: s_need=floor(78/8)=9,s_eff=9, chunk=floor(79/9)=8, sp8: st=64, en=min(72,71)=71 ✓. n_keys=72: s_need=floor(79/8)=9,s_eff=9,chunk=floor(80/9)=8, sp8: st=64, en=min(72,72)=72 ✓. n_keys=73: s_need=floor(80/8)=10, s_eff=10, chunk=floor(82/10)=8, sp9: st=72, en=min(80,73)=73 ✓ (72<73). n_keys=79: s_need=floor(86/8)=10, s_eff=10, chunk=floor(88/10)=8, sp9: st=72, en=min(80,79)=79 ✓. n_keys=80: s_need=floor(87/8)=10, s_eff=10, chunk=floor(89/10)=8, sp9: st=72, en=min(80,80)=80 ✓. n_keys=81: s_need=floor(88/8)=11, s_eff=11, chunk=floor(91/11)=8, sp10: st=80, en=min(88,81)=81 ✓. n_keys=86: s_need=floor(93/8)=11, s_eff=11, chunk=floor(96/11)=8, sp10: st=80, en=min(88,86)=86 ✓. n_keys=87: s_need=floor(94/8)=11, s_eff=11, chunk=floor(97/11)=8, sp10: st=80, en=min(88,87)=87 ✓. n_keys=95: s_need=floor(102/8)=12, s_eff=12, chunk=floor(106/12)=8, sp11: st=88, en=min(96,95)=95 ✓. n_keys=96: s_need=floor(103/8)=12, s_eff=12, chunk=floor(107/12)=8, sp11: st=88, en=min(96,96)=96 ✓.

Hypothesis: for sp < s_eff, has_keys is always true. Let's try to prove: st_pos = min(sp*chunk, n_keys). Want st_pos < en_pos = min(st_pos + chunk, n_keys). Suffices: st_pos < n_keys and chunk ≥ 1. If st_pos < n_keys, en_pos = min(st_pos+chunk, n_keys) ≥ min(st_pos + 1, n_keys) > st_pos. ✓. So need: sp*chunk < n_keys for sp ≤ s_eff-1. Hmm, suppose st_pos = min(sp*chunk, n_keys). If sp*chunk < n_keys, then st_pos = sp*chunk < n_keys ✓. If sp*chunk >= n_keys, st_pos = n_keys, en_pos = n_keys, has_keys false! So is sp*chunk >= n_keys possible for sp < s_eff? sp ≤ s_eff - 1. st_pos_raw ≤ (s_eff-1)*chunk. chunk = floor((n_keys + s_eff - 1)/s_eff) ≤ (n_keys + s_eff - 1)/s_eff. (s_eff - 1)*chunk ≤ (s_eff-1)*(n_keys + s_eff - 1)/s_eff = (s_eff-1)*n_keys/s_eff + (s_eff-1)^2/s_eff. For this to be < n_keys: (s_eff-1)*n_keys/s_eff + (s_eff-1)^2/s_eff < n_keys ⟺ (s_eff-1)^2/s_eff < n_keys*(1 - (s_eff-1)/s_eff) = n_keys/s_eff ⟺ (s_eff-1)^2 < n_keys. So if n_keys > (s_eff-1)^2, then has_keys true for all sp < s_eff. Conversely if n_keys ≤ (s_eff-1)^2, it might fail. Hmm, let's find a counterexample.

s_eff = 64: need n_keys ≤ 63*63 = 3969 for possible failure. n_keys = 3969: s_need = floor(3976/8) = 497. s_eff = min(497,64) = 64. chunk = floor((3969+63)/64) = floor(4032/64) = 63. sp=63: st_pos_raw = 63*63 = 3969. st_pos = min(3969, 3969) = 3969. en_pos = min(3969+63, 3969) = 3969. has_keys = false!!! 

So for n_keys = 3969 (pos_0 = 3968), s_eff = 64, chunk = 63, and split 63 gets st_pos = 3969 = n_keys → has_keys false. So the has_keys false branch IS reachable under the length-1 contract. Not dead. OK good, so that branch can't be eliminated.

Hmm wait, but actually let me double check s_need for n_keys=3969. s_need = (nk7)/8 where nk7 = n_keys + 7 = 3976. 3976/8 = 497 exactly. s_eff = min(497, 64) = 64. ch0 = n_keys + s_eff = 4033. ch1 = 4032. chunk = 4032/64 = 63. st0 for sp=63: 63*63 = 3969. st_pos = min(3969, 3969) = 3969. en_pos = min(4032, 3969) = 3969. has_keys = 3969 < 3969 = false. Yes. Live.

OK so which branches are PROVABLY DEAD?

Let's enumerate branches:

A. scf.if %active — external metadata condition. Under the length-1 contract, is %active always true? The contract says spans have exactly 1 token. A span with length 1 is surely "active" (non-empty). But is it provable from the source? The source doesn't state %active == 1. The contract says "spans of EXACTLY ONE token" — a span with 1 token is active (length ≥ 1 implies active?). Hmm. This is ambiguous. The question says "regardless of input". The function @g_gdn_span is opaque. But the contract "spans of EXACTLY ONE token" — if active means length > 0, then length=1 ⟹ active=true. I'd argue %active is provably true under the contract. Hmm, but is that right? "active" might mean the span is actually present in the batch (vs padding). If the span length is exactly 1, it's not empty, so active. I think yes, %active is provably true under the length-1 contract... but the task says to be careful: the source itself doesn't encode it. Let me think about what the intended answer is.

The problem statement: "Which branches or computations are PROVABLY DEAD under the length-1 contract, i.e. always true or always false regardless of input? Name the exact SSA values and the lines. Explain the proof."

So the intended answers probably include:

1. %active: always true (length-1 span is a non-empty, valid span). Hmm — but strictly, the contract is about length, not about active. A span could be inactive with length... hmm, if inactive, length would be 0, not 1. So length=1 ⟹ active. I'll list it but flag the assumption.

Hmm, wait. Let me reconsider. Actually maybe the intended reading: the contract says metadata length is exactly 1. The metadata call returns (active, length, ...). So active ∧ length==1. Actually length==1 implies active (a span with 1 token is active, presumably active = length > 0). So yes, %active ≡ true. Also %length ≡ 1 (but it's unused — dead SSA value, not a branch).

2. %val_0 = (kp <= pos_0): always true. Proven above. Lines: `%val_0 = index.cmp ule, %kp, %pos_0 : index` and the `scf.if %val_0`.

3. %pg_past_p0 = hi_m1 > pos_0: always false. Lines: `%pg_past_p0 = index.cmp ugt, %hi_m1, %pos_0 : index`. Since hi_m1 = hi_pos - 1 ≤ en_pos - 1 ≤ n_keys - 1 = pos_0. So ugt false. Then %near_pg = scalar.ori %pg_past_p0, %close_pg = %close_pg.

Wait — is that right? hi_m1 = index.sub %hi_pos, %c1. hi_pos = min(p_base + 16, en_pos). hi_pos ≤ en_pos ≤ n_keys = pos_0 + 1. So hi_m1 ≤ pos_0. ugt(hi_m1, pos_0) = false. Yes.

Hmm, but wait — could hi_m1 be... en_pos could equal n_keys = pos_0+1 only when the chunk reaches the end. hi_m1 ≤ pos_0. Yes. Always false. ✓.

4. %is_l0: lane == 0 — NOT constant (depends on lane). Not dead. Not provably true/false.

5. %sp_active = sp < s_eff — data-dependent. Not dead.

6. %has_keys — not dead (shown reachable). Not constant.

Hmm, what about the near/far branch: %near_pg = close_pg. Since pg_past_p0 is false, near_pg reduces to close_pg. Both branches reachable (close_pg true for near pages, false for far pages). So not dead, but simplifiable.

Also %nk_min == %n_keys: both pos_0 + 1. Redundant computation (the duplicate add + assume). %nk_min is used only in %nk7 = nk_min + 7. So %nk7 = n_keys + 7. The separate %nk_min/%nk7 chain folds. And nk7_b has range 8..1048583 (from assume). s_need = nk7_b / 8.

Actually wait — is s_eff provably... no, depends on pos_0.

7. %c0 additions: tok_0_v = first + 0 → first; pos_0_v = start + 0 → start. Dead add.

8. %n_keys: used for ch0 and st_pos/en_pos. Fine.

9. The store block: both is_l0 branches fine.

Now, what about the near branch's inner structure: `%p0_safe = index.max %pos_0, %hi_m1` — under the contract hi_m1 ≤ pos_0, so p0_safe = pos_0 always! And min_dist = p0_safe - hi_m1 = pos_0 - hi_m1. So min_dist is provably equal to pos_0 - hi_m1, and the max is redundant. close_pg = min_dist < 1024.

10. The per-key inner branch `%val_0` — always true → `scf.if %val_0` else branch dead. The if-body always taken.

Also inside the near branch: %in_ext_0 = dist_0 < 1024 where dist_0 = pos_0 - kp. kp ranges over [lo_pos, hi_pos). dist_0 ranges over (pos_0 - hi_pos + 1, pos_0 - lo_pos]. Is in_ext_0 always true? dist_0 = pos_0 - kp ≥ pos_0 - hi_pos + 1 ≥ ... and ≤ pos_0 - lo_pos. For the last page chunk, lo_pos could be ≤ pos_0 - 1023 → dist_0 ≥ 1024 → in_ext_0 false for those keys. So not constant. E.g., pos_0 = 5000, lo_pos = 0 → dist = 5000 ≥ 1024 → false. But wait — if lo_pos is far below pos_0, is the page "near"? near_pg = close_pg = (pos_0 - hi_m1 < 1024). Page [0,16): hi_m1 = 15, pos_0 - hi_m1 = 4985 ≥ 1024 → far branch, not near. So in the near branch, pos_0 - hi_m1 < 1024, i.e., hi_pos > pos_0 - 1023. But lo_pos could still be far? lo_pos = max(p_base, st_pos), hi_pos = min(p_base + 16, en_pos). Within a page, hi_pos - lo_pos ≤ 16. So lo_pos ≥ hi_pos - 16 > pos_0 - 1023 - 16 = pos_0 - 1039. dist_0 = pos_0 - kp where kp ≥ lo_pos: dist_0 = pos_0 - kp ≤ pos_0 - lo_pos < 1039... hmm, that could still exceed 1024! Let's see: hi_pos > pos_0 - 1023 (from close_pg: pos_0 - hi_m1 < 1024 → pos_0 - (hi_pos - 1) < 1024 → pos_0 - hi_pos < 1023 → hi_pos > pos_0 - 1023). lo_pos = hi_pos - n_in_pg... wait n_in_pg = hi_pos - lo_pos, chunk of ≤16. lo_pos ≥ hi_pos - 16. kp ∈ [lo_pos, hi_pos). Max dist_0 = pos_0 - lo_pos. lo_pos could be as low as hi_pos - 16 > pos_0 - 1023 - 16 = pos_0 - 1039. So pos_0 - lo_pos < 1039. Hmm, that's ≥ 1024 possible: e.g., pos_0 = 10000, hi_pos = 10000 (page [9984..10000)), lo_pos = 9984. dist for kp=9984: 16 < 1024. Hmm that's small. Let me construct a case where a key in a near page has dist ≥ 1024: need kp ≤ pos_0 - 1024 and hi_pos > pos_0 - 1023 (close_pg true). hi_pos - kp ≤ n_in_pg ≤ 16. kp ≤ pos_0 - 1024 and hi_pos > pos_0 - 1023 → hi_pos - kp > (pos_0 - 1023) - (pos_0 - 1024) = 1. Possible: hi_pos = pos_0 (page ending at pos_0), kp = pos_0 - 1024?? Then page spans [pos_0-1024, pos_0), that's 1024 wide, but page is ≤ 16 wide. Contradiction: hi_pos - lo_pos ≤ 16, and kp ≥ lo_pos = hi_pos - n_in_pg. hi_pos ≤ pos_0 + 1 (since hi_pos ≤ en_pos ≤ pos_0 + 1). Actually hi_pos ≤ pos_0 + 1. And hi_pos > pos_0 - 1023. lo_pos = hi_pos - n_in_pg where n_in_pg ≤ 16. kp ≥ lo_pos ≥ hi_pos - 15 ≥ (pos_0 - 1023) - 15 = pos_0 - 1038. dist = pos_0 - kp ≤ 1038. So dist can be up to 1038 > 1024. Concrete: pos_0 = 10000. Page [10000-1023-?]... hmm, let me just take: hi_pos = pos_0 (so en_pos = pos_0, page is last chunk ending at pos_0). n_in_pg = 16, lo_pos = pos_0 - 16. close_pg: pos_0 - hi_m1 = pos_0 - (pos_0 - 1) = 1 < 1024 ✓ near. kp = pos_0 - 16: dist = 16 < 1024 ✓ in_ext. Hmm that's not > 1024.

Hmm, wait, I need hi_pos > pos_0 - 1023 AND lo_pos ≤ pos_0 - 1024. Since hi_pos - lo_pos ≤ 16 (page size 16, actually page is 16 positions: p_base = pg*16, hi_pos - lo_pos ≤ 16). lo_pos ≤ pos_0 - 1024 and hi_pos ≥ lo_pos + ... ≥ pos_0 - 1024 + ... hmm, if page has 16 keys, hi_pos = lo_pos + 16 ≤ pos_0 - 1024 + 16 = pos_0 - 1008 < pos_0 - 1023? No: pos_0 - 1008 > pos_0 - 1023. OK so hi_pos > pos_0 - 1023 requires hi_pos ≥ pos_0 - 1022 (integers). lo_pos = hi_pos - 16 ≥ pos_0 - 1038. kp = lo_pos = pos_0 - 1038: dist = 1038 > 1024. But wait, is this page "near"? hi_m1 = hi_pos - 1 = pos_0 - 1023. pos_0 - hi_m1 = 1023 < 1024 ✓. Yes! So a page [pos_0-1038, pos_0-1022): hi_m1 = pos_0-1023, close_pg = true (1023<1024), near branch taken, and keys with kp ≤ pos_0 - 1024 have dist ≥ 1024 → in_ext false → rb_0 = 0 (no bias). So in_ext_0 is NOT constant. Good, it's live.

Let me double check the near condition computation again. pg_past_p0 = hi_m1 > pos_0: false always. close_pg = min_dist < cEXT where min_dist = p0_safe - hi_m1, p0_safe = max(pos_0, hi_m1) = pos_0 (since hi_m1 ≤ pos_0). So min_dist = pos_0 - hi_m1. cEXT = 1024. So close_pg = (pos_0 - hi_m1 < 1024).

Now, is the far branch reachable? Need close_pg false: pos_0 - hi_m1 ≥ 1024 → hi_m1 ≤ pos_0 - 1024 → hi_pos ≤ pos_0 - 1023. E.g., page [0,16) with pos_0 = 10000: hi_m1 = 15, dist = 9985 ≥ 1024 → far. ✓. Reachable.

11. What about `%p0_safe = index.max %pos_0, %hi_m1`: since hi_m1 ≤ pos_0 always, max = pos_0 always → min_dist = pos_0 - hi_m1. The max and the assume... %p0_safe is used only for min_dist. So provably min_dist = pos_0 - hi_m1. This is a simplification.

12. Now the store: `%is_l0` — not constant. But hold on: %is_l0 = lane == 0. Lane 0 is one thread. The pm/pl stores happen only for lane 0 (one thread per... wait, this is per workgroup with 96 threads = 3 subgroups of 32 lanes? Hmm, lanes 0..31 and wave 0..2. %lane = subgroup lane id ∈ 0..31. %wave = subgroup id ∈ 0..2. %hd = kh*3 + wave. So each workgroup covers 3 heads (hd = kh*3+wave for wave=0,1,2). For each (hd, sp) workgroup: 32 lanes compute partial over the key range. Lane 0 stores m, l for that hd. The a (vector) store is per-lane: each lane stores its own 4-wide chunk of the output. Hmm interesting: po_v[tok, hd, sp, lane, 0] — 32 lanes × 4 = 128 dims? But head dim... The value vector is 4xf32 per lane, 32 lanes → 128 floats per head per split. Plausibly head dim 128 (the 24 = 8 kh × 3 wave heads... 24 heads total).

OK, let me now also check `%is_l0` naming — "l0" might mean "lane 0" or "lowest"? It's lane==0.

13. Dead computations due to single-token: %tok_0 etc. But also — wait. Look at %length more carefully. It's unused. And also, is there

## answer

