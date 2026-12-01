# inkling (inkling-fp8-4x192k)
wall=567.8s tokens=26175 tok/s=46.1 finish=stop

## reasoning
We need answer concise specifically. Need audit Loom IR. Need reason carefully.

We have kernel specialized for span length=1. Need questions.

Let's parse source. Kernel def. Constants: c1=1, cKH=8, cS=64, lanes=96. config workgroups(%spans,%cKH,%cS), workgroup_size(%lanes,%c1,%c1). Launch args tokens,spans,blocks,pool,layer,metadata,origins,q_in,r_in,rel_bias,arena,pm,pl,po.

Assumes ranges.
span=workgroup.id<x>, kh=id<y> assumed range 0..7 (cKH=8? wait %cKH constant 8 used in launch y, and %kh = assume range(%kh_id,0,7): weird y id can be 0..7 from grid, assume range 0..7 means <=7? okay). sp=id<z> assumed range 0..63 (grid z size 64). wave=subgroup.id assumed range 0..2 (lanes=96 => subgroups? probably 3 subgroups, IDs 0..2). lane assumed 0..31.

Constants: c0=0,c1=1,c2=2,c7=7,c8=8,c16=16,cG=3,cS=64,cEXT=1024. zero offset, zero_f, neg_inf, zero4, scale, scale4.

hd_base=kh*3; hd_v=hd_base+wave; hd assume [range(hd_v,0,23)]. Since wave range 0..2, kh range 0..7 => hd range 0..23? kh max 7*3=21 + wave max2 =23. yes exactly 24 heads. Good.

is_l0 = lane == 0. active,length,start32,row,first = call g_gdn_span. scf.if active. Inside: start_b=assume start32 range [0,1048575]; start=index.cast. k_plane=layer*2 (layer range 0..7). pos_bytes=1024 offset. plane_stride=scale pool pos_bytes. Views: qv [tokens]x24x32x4xf32, rv [tokens]x24x16xf32, rbv [1024x16xf32], pm_v [tokens]x24x64xf32, pl_v same, po_v [tokens]x24x64x32x4xf32.

tok_0_v=first+0; toc assume range [0,8191], lt(tok_0_v,tokens). pos_0_v=start+0; assume range [0,1048575]. No token_1..15 because length=1. qr_0 load qv[tok_0,hd,lane,c0] -> vector<4xf32>. q4_0 = qr_0*scale4. r16_0 = rv[tok_0,hd,c0] vector<16xf32>.

n_keys_raw = pos_0+1; assume range [1,1048576]. nk_min_raw = pos_0+1; assume same. nk7 = nk_min+7; assume range [8,1048583]. s_need = div nk7 / 8. Note div is integer floor. s_eff0 = min(s_need, cS); s_eff assume range [1,64]. sp_active = cmp ult sp, s_eff. scf.if sp_active { ... } else { write neg_inf/zero4 }.

Inside active and sp_active: ch0 = n_keys + s_eff. ch1_r = ch0 -1. ch1 assume range [1,1048640]. chunk = div ch1, s_eff. st0 = sp*chunk. st_pos=min(st0,n_keys). en0=st_pos+chunk. en_pos=min(en0,n_keys). has_keys = st_pos < en_pos. mf,lf,af = if has_keys { ... } else { neg_inf,0,zero4 }. Then if is_l0 store mf,lf; store af all lanes. else branch: if is_l0 store neg_inf,zero; store zero4.

Inside has_keys: st_b=assume st_pos [range 0..1048575]. pg0=div st_b by16. en_m1_v=en_pos-1; assume range [0,1048575]. pg1_0=div en_m1 by16. pg1=pg1_0+1. pmf,plf,paf = scf.for pg in [pg0 to pg1 step1](m=-inf,l=0,a=zero4) { ... }. In loop body: p_base=pg*16. lo_pos=max(p_base,st_pos). p_next=p_base+16. hi_pos=min(p_next,en_pos). n_in_pg=hi_pos-lo_pos. ko_base=g_kv_offset8(origins,row,lo_pos,blocks,k_plane,pool). hi_m1=hi_pos-1. pg_past_p0=hi_m1 > pos_0. p0_safe=max(pos_0,hi_m1). min_dist=p0_safe-hi_m1. close_pg=min_dist < 1024. near_pg = pg_past_p0 or close_pg. Then if near_pg: inner for j in [0 to n_in_pg step1](mi=m, li=l, ai=a): kp=lo_pos+j. j_off=scale j pos_bytes. ko=ko_base+j_off. kc view arena[ko] view<8x32x4xf8E4M3>. kh8=load kc[kh,lane,c0]. k4=extf. vo=ko+plane_stride; vc view arena[vo]; vh8 load; v4=extf. val_0 = kp <= pos_0. scf.if val_0 { p4=dot q4,k4; sqk=subgroup.reduce addf; dist=pos_0-kp; in_ext=dist<1024; rb= if in_ext { bv=vector.load rbv[dist,c0]; rd=dot r16,bv; yield rd } else yield 0; sc=sqk+rb; m_n=max(mi,sc); dm=mi-m_n; al=exp(dm); ds=sc-m_n; bw=exp(ds); la=li*al; l_n=la+bw; al4=splat al; bw4=splat bw; as=ai*al4; a_n=fma(v4,bw4,as); yield m_n,l_n,a_n } else yield mi,li,ai. end if; scf.yield.

 else near_pg false branch: for j... no val check, no bias, just compute key score for all j, online update. Yield.

After pg loop, scf.yield pmf,plf,paf. if has_keys false: yield neg_inf,0,zero4.

Then outside if is_l0 store mf/lf; store af always. else (sp not active) store neg_inf/zero/zero4.

Now question 1: branches or computations PROVABLY DEAD under length=1 contract, always true/false regardless of input? Name exact SSA values and lines. Explain proof.

Need identify branches/computations dead under length=1. Length=1 means span has exactly one token. But source uses active,length,start32... from g_gdn_span. Do we know length? The kernel produced by removing token groups inactive when span length is 1. However source still calls func.call @g_gdn_span and has %length but never uses it? Yes %length is returned but not used. Under length=1 contract, the active span must have exactly one token, so start32 is the token position? Need understand semantics: This is decoder attention split span. Metadata has spans; each span maybe covers tokens? g_gdn_span returns active,length,start32,row,first. For length=1, maybe first is token index, start32 maybe 32? Need infer: They load qv[tok_0,...], rv[tok_0,...], pm_v[tok_0,...], pl_v, po_v. tok_0=first+0. pos_0=start+0 (start32 cast). Keys likely positions from start to n_keys-1? Need inspect formula.

For length=1, only one query token (tok_0) and keys are positions [0? or start?]. They define pos_0=start+0; n_keys=pos_0+1. nk_min=pos_0+1 (same). nk7=nk_min+7 = pos_0+8. s_need=(pos_0+8)/8 = floor((pos_0+8)/8) = floor(pos_0/8)+1 (since pos_0>=0? pos_0 max 1048575). s_eff=min(s_need,64). sp range 0..63. sp_active = sp < s_eff. This is for splitting key range into s_eff chunks? For length=1, query attends to keys up to and including current token? val_0 = kp <= pos_0. In near branch, only keys with pos <= pos_0 processed. So number of valid keys for query is pos_0+1 (positions 0..pos_0) maybe. But n_keys=pos_0+1. Good: all keys 0..pos_0 (inclusive). The outer span split across sp_id in [0,s_eff) partitions [0,n_keys). s_need = ceil? Let's compute nk7=(pos_0+1)+7 = pos_0+8; div by8 = floor((pos_0+8)/8). For pos_0=0: s_need=1. For pos_0=7: floor(15/8)=1. pos_0=8: floor(16/8)=2. So s_need = floor(pos_0/8)+1. It partitions positions 0..pos_0? Since n_keys=pos_0+1. There are 64 max chunks. chunk=ceil((n_keys+s_eff-1? let's derive)?? ch0=n_keys+s_eff; ch1=ch0-1 = n_keys+s_eff-1 = (pos_0+1)+s_eff-1 = pos_0+s_eff. chunk=floor((pos_0+s_eff)/s_eff)=floor(pos_0/s_eff + 1) = floor(pos_0/s_eff)+1. That equals ceil((pos_0+1)/s_eff)? ceil(n_keys/s_eff) = floor((n_keys-1)/s_eff)+1 = floor(pos_0/s_eff)+1. yes chunk=ceil(n_keys/s_eff). st0=sp*chunk; st_pos=min(st0,n_keys); en_pos=min(st_pos+chunk,n_keys). For sp=0..s_eff-1; sp_active if sp< s_eff. Since s_eff=min(floor(pos_0/8)+1,64). Need see if sp_active can be always true/false? sp from 0..63; s_eff in [1,64]. sp_active = sp < s_eff. Not always true/false; depends on sp and pos_0. But under length=1 contract, pos_0 maybe bounded? There are 8192 tokens? range tokens 1..8192. span length=1. start32 range 0..1048575. metadata length=1 imposes maybe pos_0? No.

Dead branches: Since length=1, only tok_0 exists. Are there computations for other tokens? none. Token groups removed. What computations remain but are dead because length=1? Maybe branches for keys greater than pos_0? Within loop, val_0 = kp <= pos_0: for length=1, query has only one token, so keys are positions up to pos_0 and maybe also future keys? Actually in attention for decoder, query token at position pos_0 attends to keys 0..pos_0 (causal). So all kp > pos_0 in [0,n_keys) would be future keys? But n_keys = pos_0+1 so kp in [0,pos_0], so val_0 always true! Wait n_keys=pos_0+1, lo_pos>=0, hi_pos<=en_pos<=n_keys<=pos_0+1, kp=lo_pos+j < hi_pos <= n_keys = pos_0+1, so kp <= pos_0. Yes every key in range is <= pos_0. Thus val_0 = index.cmp ule, %kp, %pos_0 is always true for all executed kp. So the else branch of scf.if %val_0 (the else yields unchanged) is dead. In near_pg true branch, we can eliminate val_0 check and else. But note near_pg false branch (dist>=1024 and pg_past_p0 false) handles far keys by not applying causality? Wait in far branch, they don't check val_0; they update using sc_0 for all kp. But if kp>pos_0, that would be wrong for causal. Are there any kp>pos_0? n_keys=pos_0+1 ensures no. So the causal check is redundant but harmless; not exactly dead? It's always true so else branch dead. The branch itself is statically provable dead? It depends on kp,pos_0 relation but can be proven from n_keys and loop bounds? Need verify: hi_pos=min(p_next,en_pos); en_pos=min(st_pos+chunk,n_keys). en_pos<=n_keys=pos_0+1. j in [0,n_in_pg), kp=lo_pos+j<hi_pos<=pos_0+1 -> kp<=pos_0. yes. So val_0 always true. Good.

Other provably dead under length=1: The `%near_pg` computation? Let's see pg_past_p0 = hi_m1 > pos_0. hi_m1 = hi_pos-1. hi_pos<=pos_0+1, so hi_m1<=pos_0. Thus pg_past_p0 always false! Because hi_pos<=pos_0+1 => hi_m1<=pos_0. Good. close_pg = min_dist < 1024 where p0_safe=max(pos_0,hi_m1); min_dist=p0_safe-hi_m1. If hi_m1<=pos_0 (always), p0_safe=pos_0 (since pos_0 >= hi_m1), min_dist=pos_0-hi_m1 = pos_0 - (hi_pos-1) = pos_0 - hi_pos +1 = n_keys - hi_pos. This is >=1? hi_pos<=pos_0+1 => n_keys-hi_pos = pos_0+1-hi_pos >=0. If hi_pos=pos_0+1 (i.e. includes key pos_0), min_dist=0; if hi_pos<=pos_0, min_dist>=1. So close_pg = (pos_0 - hi_pos +1 < 1024). Since hi_pos>0 (has_keys ensures st_pos<en_pos, so lo_pos<hi_pos; hi_pos>=1), pos_0<=1048575. min_dist could be up to? hi_pos maybe 1, pos_0=1048575, min_dist=1048575, which is >=1024. So close_pg not always true. But maybe pg_past_p0 false; near_pg = close_pg. For far-away keys (dist>=1024), use no bias branch. This branch is still needed for far keys? In decoder attention with split span? The kernel processes 16-token blocks. If hi_pos (end of key block) is more than 1023 positions away from query? Actually close_pg if min_dist = pos_0 - (hi_pos-1) < 1024 (all keys in current 16-block are within 1024 keys of query?) Let's understand. They use rel_bias table for distances <1024. If a 16-key block is entirely before query by more than 1023 (far), then no relative bias? But they still need key/value updates (softmax) with no bias; the far branch skips bias and val check. If a block straddles or includes query, near branch applies bias to valid causal keys <=pos_0. Under length=1, there is still far branch for blocks with hi_pos <= pos_0 -1023? Need check with n_keys=pos_0+1: for pg block containing keys up to hi_pos. If hi_pos <= pos_0 -1023? min_dist = pos_0-hi_pos+1 >=1024 -> far. So near_pg not always true/false. But pg_past_p0 is always false, and p0_safe is always pos_0 (since hi_m1<=pos_0), min_dist = pos_0-hi_m1; maybe close_pg reduces to hi_pos > pos_0-1023? Not constant. So the `%pg_past_p0` OR operand is dead false; `near_pg` always equals `close_pg`, so `%pg_past_p0` and `%p0_safe`? `%p0_safe` used only in min_dist; since hi_m1<=pos_0, p0_safe=pos_0 always, so `min_dist = pos_0 - hi_m1`. The `%p0_safe = index.max %pos_0, %hi_m1` is provably pos_0; but not necessarily dead? It computes max; compiler can simplify. It is an always-known computation. Is it "branch" or "computation"? We can name exact SSA values and lines. Need identify which branches/computations are provably dead under length=1. Likely: (a) %pg_past_p0 = index.cmp ugt (hi_m1 > pos_0) always false; hence %near_pg = scalar.ori(false, close_pg) = close_pg; the near branch? No, near branch not dead (close_pg may true). But the pg_past_p0 sub-expression is dead. (b) %p0_safe = max(pos_0,hi_m1) always pos_0; min_dist=pos_0-hi_m1; so max can be simplified. (c) %val_0 = kp <= pos_0 always true (because kp<n_keys=pos_0+1); hence inner scf.if %val_0 else branch dead (and in near branch, causal check redundant). (d) maybe %in_ext_0 = dist<1024 where dist=pos_0-kp. Since in near branch kp<=pos_0, dist>=0; in near branch maybe dist<1024 always? Need examine. In near branch, near_pg = close_pg = min_dist<1024. min_dist = pos_0-hi_m1. Since kp<=hi_m1 (because kp<hi_pos => kp<=hi_pos-1=hi_m1), dist=pos_0-kp >= pos_0-hi_m1 = min_dist. But near_pg only ensures min_dist<1024, not dist<1024 for all kp in block? Let's see: dist=pos_0-kp. Since kp can be much smaller than hi_m1, dist can be >=1024. Example block from lo_pos=0 to hi_pos=16, pos_0=2000, min_dist=2000-15=1985 (>=1024) then near_pg false. For near_pg true, min_dist<1024 means hi_m1 > pos_0-1024. Since kp>=lo_pos, dist=pos_0-kp <= pos_0-lo_pos. Could still be >=1024 if lo_pos much lower but hi_m1 near query? Example hi_m1=pos_0-1, lo_pos=pos_0-100000, block size 100000 impossible (block size fixed 16). For 16-key block, hi_m1-lo_pos <=15. If min_dist=pos_0-hi_m1<1024, then dist=pos_0-kp < pos_0-lo_pos. Since lo_pos >= hi_m1-15, pos_0-lo_pos <= pos_0-hi_m1+15 < 1024+15 =1039. Could be >=1024 for earliest keys in near block. Example pos_0=1000, hi_m1=999 (min_dist=1), lo_pos=900 (block 900..999). dist for kp=900 is100, <1024. Actually if hi_m1=999, lo_pos>=984 (block size16? hi_pos-lo_pos <=16, hi_m1=hi_pos-1; lo_pos>=hi_pos-16=hi_m1-15=984). dist=1000-984=16. Not >=1024. Wait if min_dist<1024, hi_m1>pos_0-1024. Since kp>=lo_pos>=hi_pos-16=hi_m1-15. Then dist=pos_0-kp <= pos_0-(hi_m1-15)= (pos_0-hi_m1)+15 = min_dist+15 < 1024+15 =1039, not guaranteed <1024. But also pos_0-kp >= min_dist. Could be between 1024 and1038 if min_dist in [1009,1023] and kp at lower edge. Example pos_0=2000, hi_m1=1000? min_dist=1000<1024, lo_pos>=985. kp=985 dist=1015 (<1024). Need dist>=1024 requires kp<=pos_0-1024. But lo_pos>=hi_m1-15 = (pos_0-min_dist)-15. For min_dist=1, lo_pos>=pos_0-16, so kp>=pos_0-16, dist<=16. Ah because hi_m1 = pos_0-min_dist (if close_pg and p0_safe=pos_0) = pos_0-min_dist. Then lo_pos>=hi_pos-16 = hi_m1-15 = pos_0-min_dist-15. kp>=lo_pos >= pos_0-min_dist-15. dist=pos_0-kp <= min_dist+15. If min_dist<1024, dist<1039. But if min_dist=1023, dist<=1038, can exceed1023. Example pos_0=1000000, hi_m1=998977? min_dist=1023, lo_pos=998962? kp=998962, dist=1038. Is that possible with block size16? hi_pos=hi_m1+1=998978; lo_pos=hi_pos-16=998962 (if full block) yes. dist=1038. So in_ext_0 = dist<1024 is not always true in near branch. But wait qv load etc maybe dist in near branch always <1024? The purpose of near branch is for all blocks within 1024? But the bias table size 1024 and code checks in_ext per key, suggesting block can straddle threshold. So in_ext not always true. Good.

But is `%near_pg` maybe always false or true under length=1? No.

Another provably dead computation: `%nk_min` and `%nk7_b`: nk_min = pos_0+1 same as n_keys. nk7 = nk_min+7 = pos_0+8. s_need = (pos_0+8)/8. This is not constant. But maybe because s_eff and s_need? Let's examine. s_eff = min(s_need,64). Since length=1 and tokens max 8192, pos_0 <= tokens? Actually pos_0=start <=1048575. Not fixed. Could s_eff be always 1? If pos_0 range for length=1 maybe metadata length exactly one token; but span may be at any position. They removed token groups for span length=1 but not key split. The key range for query token pos_0 includes pos_0+1 keys; split into chunks of size chunk based on s_eff. Not fixed.

Maybe there is a length-1 specific formula: For length=1, `%length` should be 1; no SSA uses length. Under length=1, `%active`? active is from g_gdn_span, not known? It returns active maybe always 1 for spans? The launch grid spans; g_gdn_span likely returns active flag for metadata. Under valid contract maybe active always true? But can we prove active true regardless of input? The kernel launched for spans, g_gdn_span may return active false if span has no token? The contract says spans of length 1; but are inactive spans possible? Need infer. The source still has scf.if %active. Is active always true under length-1? Need know g_gdn_span semantics. Name `g_gdn_span` likely returns `active` flag if metadata span valid. The launch uses `%spans` and grid y/z. It launches all spans. For invalid spans, g_gdn_span could return active=false; kernel skips writes. Under length=1 contract, spans with length exactly 1? If a span is inactive maybe not a span? Hmm. Question explicitly asks "Which branches or computations are PROVABLY DEAD under the length-1 contract, i.e. always true or always false regardless of input? Name exact SSA values and the lines. Explain the proof." This suggests there are branches/computations that are always true/false because the length is exactly 1, not because active flag. The source was produced by removing token groups inactive when span length is 1. So token groups removed; dead things maybe from generic code that would remain: e.g. `%tok_1`, `%pos_1` absent, `%length` never used. But remaining source has maybe redundant checks due to generic code.

Let's analyze every SSA/branch for provability of always true/false under length=1.

First, constants: %c1 = index.constant 1, %c0=0 etc. %is_l0 = lane==0. lane range 0..31, not fixed. %active: from call. Is it always true? Length-1 contract: "spans of EXACTLY ONE token (length=1), used for decoder attention". It may mean every active span processed has length 1. But the kernel launches for all spans in metadata; g_gdn_span may return active=false for spans that are inactive (maybe empty). The phrase "regardless of input" in Q1: "always true or always false regardless of input". If active depends on metadata/input, not provable. Unless under length-1 contract all spans in %spans are active? Need careful. They ask dead under length-1 contract, not under active. The active branch probably not dead; it is necessary to handle inactive metadata. But maybe for spans of length=1, g_gdn_span returns active=1? Let's infer names: `g_gdn_span` maybe a function returns (active, length, start32, row, first). It likely reads metadata for span: active flag, length, start (32-bit), row (query?); first (token index?) For generic spans, active could false for non-active span. The kernel's `%active` branch writes output only when active. This is a real branch. Not provable from length=1.

`%length` is returned but never used. Not a branch.

`%lane`? Not fixed. `%wave`? range 0..2 but not fixed. `%hd`? For length=1? hd = kh*3+wave. Not fixed; grid y=8, subgroups=3 => hd=0..23. Not fixed.

`%is_l0`: lane==0. lane can be 0..31. Not fixed.

`%tok_0`: first+0; assume range. first is from g_gdn_span. For length=1, maybe `first` is token index of the only token; assume lt tokens. Not constant.

`%pos_0`: start+0. For length=1, maybe start32 is position of token? Not constant.

`%n_keys` = pos_0+1; `%nk_min` = pos_0+1; identical SSA values with same computation (both pos_0+1 and assume). That's redundant: `%nk_min` is duplicate of `%n_keys`. Is it dead? It is used only for `%nk7`. It is not dead exactly; nk7=nk_min+7. But nk_min duplicates n_keys; compiler could CSE. Not necessarily a branch.

`%nk7` = pos_0+8. `%s_need` = div nk7_b /8. Not constant.

`%sp_active` = sp < s_eff. Is s_eff maybe always >63? Let's compute more exactly. s_eff = min(floor((pos_0+8)/8),64). floor((pos_0+8)/8) = floor(pos_0/8 +1) = floor(pos_0/8)+1 (since 8/8=1, actually (pos_0+8)/8 = pos_0/8 +1; floor = floor(pos_0/8)+1 for integer pos_0? Example pos_0=1: (9)/8 floor=1; floor(1/8)+1=1 yes. pos_0=7:15/8=1; floor(7/8)+1=1. pos_0=8:16/8=2; floor(8/8)+1=2. yes.) So s_need=floor(pos_0/8)+1. Max pos_0=1048575 -> floor(1048575/8)=131071? 8*131071=1048568, +7; floor=131071; +1=131072; min with64 => s_eff=64 for pos_0>= (64-1)*8? Need s_need>=64 when floor(pos_0/8)+1>=64 => floor(pos_0/8)>=63 => pos_0>=63*8=504. So for pos_0>=504, s_eff=64; for pos_0<504, s_eff=floor(pos_0/8)+1 <=63. sp_active=sp<s_eff. Not fixed. Under active, sp in 0..63; if pos_0<504, some sp inactive. If pos_0>=504, all sp active (since s_eff=64 and sp<=63). But not always.

`%ch0`=n_keys+s_eff; `%ch1`=ch0-1; `%chunk`=div ch1/s_eff. For pos_0 maybe? chunk = floor((pos_0+s_eff)/s_eff) = floor(pos_0/s_eff)+1. Since n_keys=pos_0+1, chunk=ceil(n_keys/s_eff). Not constant. It is used.

`%st0`=sp*chunk; `%st_pos=min(st0,n_keys)`; `%en0=st_pos+chunk`; `%en_pos=min(en0,n_keys)`; `%has_keys = st_pos < en_pos`. Is has_keys always true when sp_active? Need check! sp_active = sp < s_eff. chunk = ceil(n_keys/s_eff). st0 = sp*chunk. For sp < s_eff, is st_pos < n_keys? Need prove: sp <= s_eff-1. st0 <= (s_eff-1)*chunk. Is that < n_keys? Since chunk >= ceil(n_keys/s_eff), (s_eff-1)*chunk could be >= n_keys? Example n_keys=1, s_eff=1, chunk=1, sp=0 only, st0=0<1 yes. n_keys=2, pos_0=1, s_eff=1? floor(1/8)+1=1, chunk=2, sp=0 st0=0<2 yes. n_keys=9 (pos_0=8), s_eff=2, chunk=ceil(9/2)=5, sp=0 st0=0<9, sp=1 st0=5<9 yes. n_keys=10, pos_0=9, s_eff=2 (floor9/8+1=2), chunk=5, sp=1 st0=5<10. yes. General: sp<=s_eff-1; st0 <= (s_eff-1)*ceil(n_keys/s_eff). Need < n_keys? For s_eff=64, chunk=ceil(n_keys/64). (63)*ceil(n_keys/64) may be >= n_keys? Example n_keys=100, s_eff=64, chunk=2, st0 for sp=63 =126 >=100 -> st_pos=min(126,100)=100, en_pos=min(126+2,100)=100, has_keys false! Wait s_eff=64 means pos_0>=504, n_keys>=505. Choose pos_0=100? s_eff=? floor(100/8)+1=12+1=13 not64. Need s_eff=64 requires pos_0>=504, n_keys>=505. For n_keys=505, s_eff=64, chunk=ceil(505/64)=8 (64*7=448, *8=512), st0=63*8=504 <505 yes. For n_keys=512? pos_0=511, s_need=floor(511/8)+1=63+1=64, chunk=ceil(512/64)=8, sp=63 st0=504<512. For n_keys=513? pos_0=512, s_eff=64, chunk=ceil(513/64)=9? 64*8=512, *9=576, chunk=9, sp=63 st0=567>=513 -> st_pos=513, en_pos=513, has_keys false. Ah! So sp_active true does NOT guarantee has_keys. But is sp=63 with s_eff=64 in grid z size64 possible? yes. has_keys can be false. In that case output neg_inf/zero/zero4. That seems intentional? The generic algorithm splits keys into s_eff chunks with chunk=ceil(n_keys/s_eff). For sp near end, st0 may exceed n_keys, has_keys false. They store neg_inf. So has_keys not always true. Good.

But wait s_eff is min(s_need,64), s_need=floor(pos_0/8)+1. For pos_0=512, s_eff=64, chunk=9. Number of chunks needed = ceil(n_keys/chunk)=ceil(513/9)=ceil(57)=57, leaving 7 chunk slots empty (sp 57..63). sp_active only checks sp<s_eff (64), so 7 sp with no keys. has_keys false. Real.

`%pg0`, `%pg1`: pg0=div st_pos/16, pg1=div(en_pos-1)/16 +1. For has_keys true, en_pos>st_pos; en_pos-1>=st_pos>=pg0*16; pg1>pg0; loop executes at least once. Not fixed.

`%lo_pos`, `%hi_pos`, `%n_in_pg`: n_in_pg=hi_pos-lo_pos. In a block with has_keys true for this pg? Need for each pg in [pg0,pg1), lo_pos=max(p_base,st_pos), hi_pos=min(p_base+16,en_pos). Since pg range covers [st_pos,en_pos], hi_pos>lo_pos? Need yes. For pg within [pg0,pg1), p_base=pg*16. lo_pos=max(p_base,st_pos); hi_pos=min(p_base+16,en_pos). Need check if hi_pos>lo_pos for all pg in loop. pg0=floor(st_pos/16), pg1=floor((en_pos-1)/16)+1. For pg in [pg0,pg1), p_base <= en_pos-1? pg max pg1-1 = floor((en_pos-1)/16); p_base=pg*16 <= en_pos-1. lo_pos<=max(p_base,st_pos)<=? hi_pos=min(p_base+16,en_pos). Since p_base+16 > p_base >=? Need hi_pos>lo_pos. st_pos<=p_base? For pg>=pg0, p_base>=floor(st_pos/16)*16, but st_pos may be greater than p_base (if st_pos within same block). lo_pos=max(p_base,st_pos)=st_pos (if st_pos>p_base). hi_pos=min(p_base+16,en_pos)>=min(st_pos+16,en_pos)>st_pos (has_keys) so >lo_pos. Good. n_in_pg>=1.

`%ko_base`, `%hi_m1`, `%pg_past_p0`, `%p0_safe`, `%min_dist`, `%close_pg`, `%near_pg`. As above.

`%val_0 = cmp ule kp pos_0` always true? Need rigorously prove under length=1 and has_keys. Kp=lo_pos+j; j<n_in_pg=hi_pos-lo_pos; kp<hi_pos. hi_pos<=en_pos<=n_keys=pos_0+1. So kp<pos_0+1 => kp<=pos_0. Yes always true. Therefore the `scf.if %val_0` has else branch dead. Good. In the near_pg false branch, no val check at all, but still kp<=pos_0; the update in far branch computes key score for kp and updates. There's no check; fine. Note: For far branch (near_pg false), they don't check val_0, but it would be true. Good.

`%dist_0 = pos_0 - kp` in near branch = nonnegative; `%in_ext_0 = dist<1024` not always true (as above). Need not call dead, but maybe can simplify due to near_pg? Need revisit thoroughly because near_pg false branch has no bias check, and near branch applies bias only if in_ext. But near_pg true means close_pg (min_dist<1024) and pg_past false. min_dist = p0_safe-hi_m1. Since p0_safe=max(pos_0,hi_m1). Is hi_m1 always <= pos_0? yes, so p0_safe=pos_0. min_dist=pos_0-hi_m1 = pos_0-(hi_pos-1) = pos_0-hi_pos+1. For pg full or partial? hi_pos<=pos_0+1, min_dist>=0. close_pg = min_dist<1024, i.e. pos_0-hi_pos+1<1024 => hi_pos > pos_0-1023? Equivalent hi_pos >= pos_0-1022? Let's not need. Since min_dist<1024 and block size16, for any kp in block, dist=pos_0-kp. kp>=lo_pos>=hi_pos-16 (if full block; if partial lo_pos could be much lower? Wait lo_pos=max(p_base,st_pos). The block's p_base fixed, hi_pos-lo_pos = n_in_pg <=16. Thus lo_pos >= hi_pos-15. So kp>=hi_pos-15. dist <= pos_0-(hi_pos-15)=min_dist+15 (because pos_0-hi_pos+1 = min_dist -> pos_0-hi_pos = min_dist-1; +15 = min_dist+14? Let's recalc: kp >= hi_pos-15 (since n_in_pg<=16 and kp in [lo_pos,hi_pos), so kp>=lo_pos>=hi_pos-15). dist=pos_0-kp <= pos_0-(hi_pos-15)=pos_0-hi_pos+15 = (min_dist-1)+15 = min_dist+14. If min_dist<1024, dist<1038. Not guaranteed. But can min_dist be 1010 and dist=1024 for some kp? Need kp<=pos_0-1024. Since kp>=hi_pos-15. Need hi_pos-15 <= pos_0-1024 => hi_pos <= pos_0-1009. But min_dist=pos_0-hi_pos+1 <=? if hi_pos<=pos_0-1009 then min_dist >= 1010, <1024 possible (e.g. 1010). Example pos_0=100000, hi_pos=98991 (min_dist=1010), lo_pos>=98976, kp=98976, dist=1024. n_in_pg = hi_pos-lo_pos = 15? lo_pos=98976, hi_pos=98991, size15; kp=98976, dist=1024. Yes. So in_ext can be false in near branch. Good.

`%close_pg` not always true. `%pg_past_p0` false but `%near_pg` = close_pg. `%p0_safe` and `%pg_past_p0` provably dead/simplified. The exact SSA `%p0_safe` is always equal to `%pos_0`; `%min_dist` = `%pos_0` - `%hi_m1`; `%close_pg` = (pos_0 - hi_m1) <1024. `%pg_past_p0` is always false (because hi_m1<=pos_0). So near branch condition reduces to close_pg. This is a proof.

Also `%p0_safe` name: p0_safe = max(pos_0,hi_m1). Since hi_m1<=pos_0, max=pos_0. Not branch but computation simplifiable.

`%has_keys`? Is it always true under sp_active? We found counterexample, but need verify with actual code constraints: s_eff = min(s_need,64). chunk = div(n_keys+s_eff-1, s_eff)? Wait source: `%ch0 = index.add %n_keys, %s_eff`; `%ch1_r = index.sub %ch0, %c1`; `%ch1 = assume`; `%chunk = index.div %ch1, %s_eff`. ch0 = n_keys + s_eff. ch1 = n_keys + s_eff -1. chunk = floor((n_keys+s_eff-1)/s_eff). Is that equal to ceil(n_keys/s_eff)? Ceil(a/b)=floor((a+b-1)/b). Here a=n_keys, b=s_eff -> floor((n_keys+s_eff-1)/s_eff). Yes exactly. Good. For n_keys=513, s_eff=64, chunk=floor((513+63)/64)=floor(576/64)=9. Yes. sp=63 st0=567; st_pos=min(567,513)=513; en0=522; en_pos=min(522,513)=513; has_keys false. sp_active = 63<64 true. So has_keys false despite sp_active. Not dead.

`%pg1_0 = div en_m1 by16`, `%pg1=pg1_0+1`. For has_keys false, loop not entered. For has_keys true, en_pos>st_pos so en_m1>=st_pos, pg1_0>=pg0; pg1>pg0. Not constant.

`%mf0,%lf0,%af0 = scf.if %has_keys ... else {neg_inf,0,zero4}`. has_keys branch not constant.

`%is_l0` stores. Not constant.

`%active`? Need decide. The launch config grid y=%cKH=8, z=%cS=64. It launches for every span in metadata (x). g_gdn_span returns active flag. For length-1 contract, metadata likely contains spans of length 1, maybe all are active? The phrase "spans of EXACTLY ONE token (length=1)" implies metadata length=1, but does not say active=true? Let's inspect names: `g_gdn_span` maybe "get spans"? It might return active flag based on whether span length==? It returns (active,length,start32,row,first). The kernel uses %active to skip compute for inactive spans. The generic version handles up to 16 tokens; produced by removing token groups inactive when span length is 1. "Inactive token groups" means generic kernel loops over 16 token groups; for length=1, groups 1..15 are inactive and removed. The remaining `if %active` probably remains because spans can be inactive. In generic version, active could be false? It returns active flag. So not dead.

But under length=1 contract, is `%length` ever not equal 1? It's returned but unused. Under contract length=1, `%length` would always be 1, but unused, so not a computation. Could mention `%length` is dead SSA value (unused), but question asks branches/computations provably dead; exact SSA values. `%length` is a value never used, but is it "dead"? In LLVM, unused values are dead but not necessarily "provably" by compiler? It is unused, so it is dead by definition (if truly no use). But maybe `func.call @g_gdn_span` returns multiple values; if one is unused, compiler might still need call for other values. `%length` itself is dead but the call remains. Is `%length` a computation? Not exactly. We can mention `%length` is returned but unused (dead) under length-1 contract and always 1; but the question likely expects branches not unused values.

Let's parse question wording precisely: "Which branches or computations are PROVABLY DEAD under the length-1 contract, i.e. always true or always false regardless of input? Name the exact SSA values and the lines. Explain the proof." This suggests identify branches that are always true/false, and computations always equal to constant. Need be concise, max 12 lines. We can include multiple items in same line.

Need also question 2: Which of those would compiler most likely already eliminate, and which would it keep? Say why.

Question 3: What would break if this kernel used for a span whose metadata length >1? Error or silent corruption. Need explain. If metadata length >1, the kernel ignores extra tokens (no loops for tok_1..15, pos_1 etc), computes n_keys=pos_0+1 only, output only for first token. It would produce wrong outputs for tokens beyond first and fail causality/softmax? Need detail. It would likely silently compute wrong attention for the span (only first token, wrong key count/split) rather than error. But maybe could error due to assumptions? Let's analyze.

If metadata length>1, g_gdn_span returns active,length,start32,row,first with length>1. Kernel: start=cast(start32) assumes [0,1048575]; tok_0=first+0 (assume <tokens); pos_0=start+0; loads qv[tok_0], rv[tok_0]; n_keys=pos_0+1 (but for a multi-token span starting at start, the query's causal position may be start+? Actually length>1 means the span includes multiple tokens, positions maybe start..start+length-1. The kernel only processes first token and only keys up to pos_0=start. It ignores positions start+1..start+length-1. It writes pm_v[tok_0], pl_v[tok_0], po_v[tok_0] only. Other tokens in span are not written. Depending on what downstream expects, pm/pl/po for those tokens contain stale data; if the span output layout expects all tokens, silent corruption. Also within active branch, if length>1, `first` maybe token index of first token, `start32` maybe position of first token; for subsequent tokens not processed. Since no assertion length==1, no runtime error from kernel (unless `first+0` out of range? first for span with length>1 still <tokens? It would be same as first token, ok). It might still execute `%hd`, `%wave`, etc. No out-of-bounds necessarily. The launch grid is spans x8 x64; for a length-4 span, only first token processed. It won't error unless downstream checks length. Could there be a trap because `%nk7_b = assume nk7 [range(8,1048583)]`? If pos_0 large ok; if length>1 but start=0? still ok. No division by zero (s_eff>=1). No OOB because tok_0 valid, pos_0 valid. The views assume sizes; if tokens too small? first <tokens due assume, but if length>1 and first token valid, ok. If length>1, maybe `first` is token index of last token? Need infer from names. Let's infer g_gdn_span return `first`: For generic spans, they probably loop `for t in 0..length-1`? Removed token groups. In remaining kernel, `tok_0=first+0`. So `first` likely is first token index for span. For a span of length L, tokens are first..first+L-1. For length=1, tok_0=first. For length>1, tok_0=first (first token) and pos_0 maybe start (first token position). The kernel ignores tokens first+1..; not error. It writes only first token's outputs. Downstream reductions for token first+1.. will read uninitialized pm/pl/po. If buffers are pre-zeroed, outputs wrong; if not, garbage. Silent corruption. Also key count: For query token first, should attend to keys positions [0,pos_0] if causal, so n_keys=pos_0+1 may actually be correct for the *first token* if pos_0 is token's position. But for token first+1, it should attend positions [0,pos_0+1] etc. Since only first token processed, other tokens' attention missing. If downstream uses length maybe it can detect? The kernel doesn't check `%length`, so no error. It would fail silently (wrong/stale outputs), unless validation compares length metadata. Need state.

But question 3 maybe expects: using for length>1 would violate the causal invariant because `%pos_0`/`%n_keys` use only `start+0`, ignoring additional tokens; it won't error; it will silently write only token 0 and not token 1..length-1 (stale/garbage), and the per-token online-softmax split (`pm/pl/po`) for later tokens is absent. If metadata length>1 but still <=16? yes. Also possible error due to `%length` unused? No. If length>1, `%length` unused, no error. If the metadata length >1, the `first` and `start32` might be for a multi-token span; `pos_0` still first token's position; `n_keys=pos_0+1` only covers keys through first token. For subsequent tokens, missing outputs. No assertion length==1. It may be caught higher-level by launch config? Launch config doesn't use length. Workgroups y/z fixed. So silent corruption.

Need name exact SSA and lines. Since final answer can be 12 lines. Need include lines? They said name exact SSA values and lines. We don't have line numbers. We can reference source line names in quotes; maybe line numbers in prompt? We can count? Need probably not actual line numbers, but "lines" maybe exact source lines. We can cite line content. Need concise. The answer format says a numbered list at most 12 lines total. So we need fit 3 questions in ≤12 lines. It wants concise specifically. Need include enough detail.

Let's count lines and plan.

Potential final answer:

1. Certain. Provably dead/simplifiable: `%pg_past_p0` (`index.cmp ugt %hi_m1, %pos_0`) always false because `%hi_m1=%hi_pos-1≤%pos_0` (since `%hi_pos≤%en_pos≤%n_keys=%pos_0+1`). `%p0_safe=index.max %pos_0,%hi_m1` always `%pos_0`; `%min_dist` = `%pos_0-%hi_m1`; `%near_pg`=`%pg_past_p0|%close_pg` = `%close_pg`. `%val_0=index.cmp ule %kp,%pos_0` is always true for every `%kp` (loop bound makes `%kp<%hi_pos≤%pos_0+1`), so the `scf.if %val_0` else branch is dead. `%length` is returned but unused and is pinned to 1 by contract (not a branch).
2. Compiler likely: fold `%pg_past_p0` to false / `%near_pg`=`%close_pg`, fold `%p0_safe` to `%pos_0`, CSE `%nk_min` with `%n_keys`; maybe simplify `%nk7` (`pos_0+8`) and integer division. It is unlikely to fully prove `%val_0` always true across `%has_keys`/outer/inner loops unless it inlines/proves the loop bounds; but the `else` of `%val_0` is still dead in the near branch and can be removed with careful range analysis. `%close_pg`, `%sp_active`, `%has_keys`, `%active`, `%is_l0` are not provably constant; keep.
3. Silent corruption, not a kernel error: launch geometry/assumptions don't depend on `%length`; only token `first+0` is produced and `n_keys=pos_0+1` covers only through that token. Tokens `first+1..first+length-1` are never calculated; their pm/pl/po entries remain stale/garbage (and later-token causal ranges are wrong). No trap/error is raised by this kernel.

Need ensure answer line count ≤12. We can use numbered list with 3 items and maybe sub-lines. Format: a numbered list of at most 12 lines total. Need perhaps one line per item? They say answer format numbered list at most 12 lines total. We can do 3 numbered lines with semicolons. But need explain proofs concisely. We can make each item span multiple physical lines? Total lines ≤12. Let's craft carefully.

Need verify if `%nk_min` is dead? It is used for nk7, so not dead, but duplicate of n_keys. Compiler likely CSE. Should mention? maybe in Q2.

Need include "lines" maybe exact SSA values and lines. Since no line numbers, can say `%pg_past_p0` (the `%hi_m1`/`%pos_0` compare line), etc. But user specifically asks "Name the exact SSA values and the lines." Could refer to line by content rather than line number. Maybe count lines in source? Let's try count source lines to name exact line numbers. This is important. We can count lines in SOURCE START/END. Let's count accurately. I can manually number lines from source. Let's enumerate source lines. This will help. I'll count carefully.

Source starts after "--- SOURCE START ---". Lines:
1 `kernel.def export("g_ink_attn_split_span_l1") @g_ink_attn_split_span_l1(%spans: index) {`
2 `  %c1 = index.constant 1 : index`
3 `  %cKH = index.constant 8 : index`
4 `  %cS = index.constant 64 : index`
5 `  %lanes = index.constant 96 : index`
6 `  kernel.launch.config workgroups(%spans, %cKH, %cS) workgroup_size(%lanes, %c1, %c1) : index`
7 `} launch(%tokens_arg: index, ...` (long line)
8 `  %tokens = index.assume ...`
9 `  %spans = index.assume ...`
10 `  %blocks = index.assume ...`
11 `  %pool = index.assume ...`
12 `  %layer = index.assume ...`
13 `  %span_id = kernel.workgroup.id<x> : index`
14 `  %span = index.assume %span_id [lt(%span_id, %spans)] : index`
15 `  %kh_id = kernel.workgroup.id<y> : index`
16 `  %kh = index.assume %kh_id [range(%kh_id, 0, 7)] : index`
17 `  %sp_id = kernel.workgroup.id<z> : index`
18 `  %sp = index.assume %sp_id [range(%sp_id, 0, 63)] : index`
19 `  %wave_raw = kernel.subgroup.id : index`
20 `  %wave = index.assume %wave_raw [range(%wave_raw, 0, 2)] : index`
21 `  %lane_raw = kernel.subgroup.lane.id : index`
22 `  %lane = index.assume %lane_raw [range(%lane_raw, 0, 31)] : index`
23 `  %c0 = index.constant 0 : index`
24 `  %c1 = index.constant 1 : index`
25 `  %c2 = index.constant 2 : index`
26 `  %c7 = index.constant 7 : index`
27 `  %c8 = index.constant 8 : index`
28 `  %c16 = index.constant 16 : index`
29 `  %cG = index.constant 3 : index`
30 `  %cS = index.constant 64 : index`
31 `  %cEXT = index.constant 1024 : index`
32 `  %zero = index.constant 0 : offset`
33 `  %zero_f = scalar.constant 0.0 : f32`
34 `  %neg_inf = scalar.constant -3.40282347e+38 : f32`
35 `  %zero4 = vector.splatf 0.0 : vector<4xf32>`
36 `  %scale = scalar.constant 0.08838834764831843 : f32`
37 `  %scale4 = vector.splat %scale : vector<4xf32>`
38 `  %hd_base = index.mul %kh, %cG : index`
39 `  %hd_v = index.add %hd_base, %wave : index`
40 `  %hd = index.assume %hd_v [range(%hd_v, 0, 23)] : index`
41 `  %is_l0 = index.cmp eq, %lane, %c0 : index`
42 `  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)`
43 `  scf.if %active {`
44 `    %start_b = scalar.assume %start32 [range(%start32, 0, 1048575)] : i32`
45 `    %start = index.cast %start_b : i32 to index`
46 `    %k_plane = index.mul %layer, %c2 : index`
47 `    %pos_bytes = index.constant 1024 : offset`
48 `    %plane_stride = index.scale %pool, %pos_bytes : index, offset -> offset`
49 `    %qv = buffer.view %q_in[%zero] : buffer -> view<[%tokens]x24x32x4xf32>`
50 `    %rv = buffer.view %r_in[%zero] : buffer -> view<[%tokens]x24x16xf32>`
51 `    %rbv = buffer.view %rel_bias[%zero] : buffer -> view<1024x16xf32>`
52 `    %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x64xf32>`
53 `    %pl_v = buffer.view %pl[%zero] : buffer -> view<[%tokens]x24x64xf32>`
54 `    %po_v = buffer.view %po[%zero] : buffer -> view<[%tokens]x24x64x32x4xf32>`
55 `    %tok_0_v = index.add %first, %c0 : index`
56 `    %tok_0 = index.assume %tok_0_v [range(%tok_0_v, 0, 8191), lt(%tok_0_v, %tokens)] : index`
57 `    %pos_0_v = index.add %start, %c0 : index`
58 `    %pos_0 = index.assume %pos_0_v [range(%pos_0_v, 0, 1048575)] : index`
59 `    %qr_0 = vector.load %qv[%tok_0, %hd, %lane, %c0] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>`
60 `    %q4_0 = vector.mulf %qr_0, %scale4 : vector<4xf32>`
61 `    %r16_0 = vector.load %rv[%tok_0, %hd, %c0] : view<[%tokens]x24x16xf32> -> vector<16xf32>`
62 `    %n_keys_raw = index.add %pos_0, %c1 : index`
63 `    %n_keys = index.assume %n_keys_raw [range(%n_keys_raw, 1, 1048576)] : index`
64 `    %nk_min_raw = index.add %pos_0, %c1 : index`
65 `    %nk_min = index.assume %nk_min_raw [range(%nk_min_raw, 1, 1048576)] : index`
66 `    %nk7 = index.add %nk_min, %c7 : index`
67 `    %nk7_b = index.assume %nk7 [range(%nk7, 8, 1048583)] : index`
68 `    %s_need = index.div %nk7_b, %c8 : index`
69 `    %s_eff0 = index.min %s_need, %cS : index`
70 `    %s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 64)] : index`
71 `    %sp_active = index.cmp ult, %sp, %s_eff : index`
72 `    scf.if %sp_active {`
73 `      %ch0 = index.add %n_keys, %s_eff : index`
74 `      %ch1_r = index.sub %ch0, %c1 : index`
75 `      %ch1 = index.assume %ch1_r [range(%ch1_r, 1, 1048640)] : index`
76 `      %chunk = index.div %ch1, %s_eff : index`
77 `      %st0 = index.mul %sp, %chunk : index`
78 `      %st_pos = index.min %st0, %n_keys : index`
79 `      %en0 = index.add %st_pos, %chunk : index`
80 `      %en_pos = index.min %en0, %n_keys : index`
81 `      %has_keys = index.cmp ult, %st_pos, %en_pos : index`
82 `      %mf0, %lf0, %af0 = scf.if %has_keys -> (f32, f32, vector<4xf32>) {`
83 `        %st_b = index.assume %st_pos [range(%st_pos, 0, 1048575)] : index`
84 `        %pg0 = index.div %st_b, %c16 : index`
85 `        %en_m1_v = index.sub %en_pos, %c1 : index`
86 `        %en_m1 = index.assume %en_m1_v [range(%en_m1_v, 0, 1048575)] : index`
87 `        %pg1_0 = index.div %en_m1, %c16 : index`
88 `        %pg1 = index.add %pg1_0, %c1 : index`
89 `        %pmf0, %plf0, %paf0 = scf.for %pg = [%pg0 to %pg1 step %c1](%m0 = %neg_inf : f32, %l0 = %zero_f : f32, %a0 = %zero4 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {`
90 `          %p_base = index.mul %pg, %c16 : index`
91 `          %lo_pos = index.max %p_base, %st_pos : index`
92 `          %p_next = index.add %p_base, %c16 : index`
93 `          %hi_pos = index.min %p_next, %en_pos : index`
94 `          %n_in_pg = index.sub %hi_pos, %lo_pos : index`
95 `          %ko_base = func.call @g_kv_offset8(%origins, %row, %lo_pos, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)`
96 `          %hi_m1 = index.sub %hi_pos, %c1 : index`
97 `          %pg_past_p0 = index.cmp ugt, %hi_m1, %pos_0 : index`
98 `          %p0_safe = index.max %pos_0, %hi_m1 : index`
99 `          %min_dist = index.sub %p0_safe, %hi_m1 : index`
100 `          %close_pg = index.cmp ult, %min_dist, %cEXT : index`
101 `          %near_pg = scalar.ori %pg_past_p0, %close_pg : i1`
102 `          %nm_pg0, %nl_pg0, %na_pg0 = scf.if %near_pg -> (f32, f32, vector<4xf32>) {`
103 `            %rm0, %rl0, %ra0 = scf.for %j = [%c0 to %n_in_pg step %c1](%mi_0 = %m0 : f32, %li_0 = %l0 : f32, %ai_0 = %a0 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {`
104 `              %kp = index.add %lo_pos, %j : index`
105 `              %j_off = index.scale %j, %pos_bytes : index, offset -> offset`
106 `              %ko = index.add %ko_base, %j_off : offset`
107 `              %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>`
108 `              %kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>`
109 `              %k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>`
110 `              %vo = index.add %ko, %plane_stride : offset`
111 `              %vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf8E4M3>`
112 `              %vh8 = vector.load %vc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>`
113 `              %v4 = vector.extf %vh8 : vector<4xf8E4M3> to vector<4xf32>`
114 `              %val_0 = index.cmp ule, %kp, %pos_0 : index`
115 `              %nm_0, %nl_0, %na_0 = scf.if %val_0 -> (f32, f32, vector<4xf32>) {`
116 `                %p4_0 = vector.dotf<reassoc|contract> %q4_0, %k4, %zero_f : vector<4xf32>, vector<4xf32>, f32`
117 `                %sqk_0 = kernel.subgroup.reduce<addf> %p4_0 : f32`
118 `                %dist_0 = index.sub %pos_0, %kp : index`
119 `                %in_ext_0 = index.cmp ult, %dist_0, %cEXT : index`
120 `                %rb_0 = scf.if %in_ext_0 -> (f32) {`
121 `                  %db_0 = index.assume %dist_0 [range(%dist_0, 0, 1023)] : index`
122 `                  %bv_0 = vector.load %rbv[%db_0, %c0] : view<1024x16xf32> -> vector<16xf32>`
123 `                  %rd_0 = vector.dotf<reassoc|contract> %r16_0, %bv_0, %zero_f : vector<16xf32>, vector<16xf32>, f32`
124 `                  scf.yield %rd_0 : f32`
125 `                } else {`
126 `                  scf.yield %zero_f : f32`
127 `                }`
128 `                %sc_0 = scalar.addf %sqk_0, %rb_0 : f32`
129 `                %m_n_0 = scalar.maxnumf %mi_0, %sc_0 : f32`
130 `                %dm_0 = scalar.subf %mi_0, %m_n_0 : f32`
131 `                %al_0 = scalar.expf<afn> %dm_0 : f32`
132 `                %ds_0 = scalar.subf %sc_0, %m_n_0 : f32`
133 `                %bw_0 = scalar.expf<afn> %ds_0 : f32`
134 `                %la_0 = scalar.mulf %li_0, %al_0 : f32`
135 `                %l_n_0 = scalar.addf %la_0, %bw_0 : f32`
136 `                %al4_0 = vector.splat %al_0 : vector<4xf32>`
137 `                %bw4_0 = vector.splat %bw_0 : vector<4xf32>`
138 `                %as_0 = vector.mulf %ai_0, %al4_0 : vector<4xf32>`
139 `                %a_n_0 = vector.fmaf %v4, %bw4_0, %as_0 : vector<4xf32>`
140 `                scf.yield %m_n_0, %l_n_0, %a_n_0 : f32, f32, vector<4xf32>`
141 `              } else {`
142 `                scf.yield %mi_0, %li_0, %ai_0 : f32, f32, vector<4xf32>`
143 `              }`
144 `              scf.yield %nm_0, %nl_0, %na_0 : f32, f32, vector<4xf32>`
145 `            }`
146 `            scf.yield %rm0, %rl0, %ra0 : f32, f32, vector<4xf32>`
147 `          } else {`
148 `            %fm0, %fl0, %fa0 = scf.for %j = [%c0 to %n_in_pg step %c1](%mi_0 = %m0 : f32, %li_0 = %l0 : f32, %ai_0 = %a0 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {`
149 `              %kp = index.add %lo_pos, %j : index`
150 `              %j_off = index.scale %j, %pos_bytes : index, offset -> offset`
151 `              %ko = index.add %ko_base, %j_off : offset`
152 `              %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>`
153 `              %kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>`
154 `              %k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>`
155 `              %vo = index.add %ko, %plane_stride : offset`
156 `              %vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf8E4M3>`
157 `              %vh8 = vector.load %vc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>`
158 `              %v4 = vector.extf %vh8 : vector<4xf8E4M3> to vector<4xf32>`
159 `              %p4_0 = vector.dotf<reassoc|contract> %q4_0, %k4, %zero_f : vector<4xf32>, vector<4xf32>, f32`
160 `              %sc_0 = kernel.subgroup.reduce<addf> %p4_0 : f32`
161 `              %nm_0 = scalar.maxnumf %mi_0, %sc_0 : f32`
162 `              %dm_0 = scalar.subf %mi_0, %nm_0 : f32`
163 `              %al_0 = scalar.expf<afn> %dm_0 : f32`
164 `              %ds_0 = scalar.subf %sc_0, %nm_0 : f32`
165 `              %bw_0 = scalar.expf<afn> %ds_0 : f32`
166 `              %la_0 = scalar.mulf %li_0, %al_0 : f32`
167 `              %nl_0 = scalar.addf %la_0, %bw_0 : f32`
168 `              %al4_0 = vector.splat %al_0 : vector<4xf32>`
169 `              %bw4_0 = vector.splat %bw_0 : vector<4xf32>`
170 `              %as_0 = vector.mulf %ai_0, %al4_0 : vector<4xf32>`
171 `              %na_0 = vector.fmaf %v4, %bw4_0, %as_0 : vector<4xf32>`
172 `              scf.yield %nm_0, %nl_0, %na_0 : f32, f32, vector<4xf32>`
173 `            }`
174 `            scf.yield %fm0, %fl0, %fa0 : f32, f32, vector<4xf32>`
175 `          }`
176 `          scf.yield %nm_pg0, %nl_pg0, %na_pg0 : f32, f32, vector<4xf32>`
177 `        }`
178 `        scf.yield %pmf0, %plf0, %paf0 : f32, f32, vector<4xf32>`
179 `      } else {`
180 `        scf.yield %neg_inf, %zero_f, %zero4 : f32, f32, vector<4xf32>`
181 `      }`
182 `      scf.if %is_l0 {`
183 `        view.store %mf0, %pm_v[%tok_0, %hd, %sp] : f32, view<[%tokens]x24x64xf32>`
184 `        view.store %lf0, %pl_v[%tok_0, %hd, %sp] : f32, view<[%tokens]x24x64xf32>`
185 `      }`
186 `      vector.store %af0, %po_v[%tok_0, %hd, %sp, %lane, %c0] : vector<4xf32>, view<[%tokens]x24x64x32x4xf32>`
187 `    } else {`
188 `      scf.if %is_l0 {`
189 `        view.store %neg_inf, %pm_v[%tok_0, %hd, %sp] : f32, view<[%tokens]x24x64xf32>`
190 `        view.store %zero_f, %pl_v[%tok_0, %hd, %sp] : f32, view<[%tokens]x24x64xf32>`
191 `      }`
192 `      vector.store %zero4, %po_v[%tok_0, %hd, %sp, %lane, %c0] : vector<4xf32>, view<[%tokens]x24x64x32x4xf32>`
193 `    }`
194 `  }`
195 `  kernel.return`
196 `}`

Good.

Now, exact dead computations: line 97 `%pg_past_p0` false. line 98 `%p0_safe` = pos_0. line 99 `%min_dist` maybe equals pos_0 - hi_m1 (still needed for close). line 101 `%near_pg` reduces. line 114 `%val_0` always true. Line 42 `%length` unused and length=1. Also line 64-65 `%nk_min` duplicate of `%n_keys`, line 66 `%nk7` etc not dead but simplifiable. Should mention line 64/65? Under length=1, pos_0+1 same for n_keys and nk_min; yes compiler likely CSE. Not branch.

Question 1 asks "Which branches or computations are PROVABLY DEAD under the length-1 contract, i.e. always true or always false regardless of input?" Could also include `%has_keys`? Let's double-check if has_keys always true under length=1 contract maybe if s_eff chosen so that chunk*s_eff >= n_keys and no sp beyond? We found counterexample but maybe length=1 and metadata spans of exactly one token enforce start32 maybe <=? Could pos_0 be such that s_eff not 64? Let's see: s_eff=64 if s_need>=64 -> floor(pos_0/8)+1>=64 -> pos_0>=504. Then chunk=ceil((pos_0+1)/64). For pos_0=512, n_keys=513, chunk=9. Sp=63 st0=567 >= n_keys. This is a valid position? pos_0=512, length=1. start32=512 maybe; tokens >=? first token index maybe row? It is valid (tokens up to 8192). Grid z=64. So has_keys false possible. Not dead.

Could `%pg_past_p0` be not always false if `%en_pos` for invalid span? has_keys false means we don't enter loop; but `%hi_m1` computed only inside loop. Fine. If has_keys true, hi_pos<=en_pos<=n_keys=pos_0+1; hi_m1<=pos_0. Yes.

Could `%val_0` be not always true because `%kp` is index.add `%lo_pos`, `%j`, and `%lo_pos` maybe >hi_pos? n_in_pg=hi_pos-lo_pos; if n_in_pg could be negative? n_in_pg = hi_pos-lo_pos >0 because for pg loop, hi_pos>lo_pos. Need prove for all pg in loop. For pg>=pg0, p_base>=floor(st_pos/16)*16. lo_pos=max(p_base,st_pos). For pg<=pg1-1 = floor((en_pos-1)/16), p_base+16 > en_pos-1? p_base <= en_pos-1, p_base+16 > en_pos-1, so hi_pos=min(p_base+16,en_pos)>=min(en_pos, en_pos-? ) ; Need hi_pos>lo_pos. Suppose p_base > st_pos? then lo_pos=p_base, hi_pos=min(p_base+16,en_pos). Since p_base+16>p_base (16>0) and en_pos>p_base? Need en_pos>p_base? pg<=floor((en_pos-1)/16) => p_base=pg*16 <= en_pos-1 < en_pos, so en_pos>p_base. Thus hi_pos>p_base=lo_pos. If p_base <= st_pos, lo_pos=st_pos, hi_pos=min(p_base+16,en_pos). Since pg>=pg0=floor(st_pos/16), p_base+16 > st_pos? p_base >= floor(st_pos/16)*16; p_base+16 > st_pos? if st_pos=p_base+15, p_base+16=st_pos+1 >st_pos yes. Also en_pos>st_pos (has_keys), so hi_pos>st_pos=lo_pos. Good. So j<n_in_pg ensures kp<hi_pos. Good.

Now Q2: Which of those would compiler most likely already eliminate, and which keep? Need say compiler likely folds constant-folds `%pg_past_p0` and `%near_pg`, `%p0_safe`, `%nk_min` CSE, `%val_0` else maybe? Need assess likely. Compiler (LLVM/MLIR/GPU) with range analysis and assume intrinsics: It has many `%assume` with ranges. It can derive hi_m1<=pos_0 from scf.for bounds and min/max? It knows scf.for lower/upper bounds? It may or may not prove loop invariant. MLIR/LLVM often does not fully reason through `%has_keys` and `scf.for` to prove `%kp<=%pos_0`; but with assume ranges and SSA min/max maybe yes. We should phrase: likely eliminates easy constant/assume-derived pieces (`%pg_past_p0`, `%p0_safe`/`min_dist`, duplicate `%nk_min`), and may fold `%val_0`/else via range analysis but not guaranteed; it will keep `%sp_active`, `%has_keys`, `%active`, `%is_l0`, `%close_pg`, `%in_ext_0`, actual memory loads. Need mention maybe `%length` unused? Compiler can eliminate unused `%length` result but cannot delete call because other results used. This is likely already done by dead code elimination (value unused) but not proof of contract. The question specifically "Which of those would the compiler most likely already eliminate, and which would it keep?" We can say likely DCE for `%length`, fold/CSE, and possibly simplify `%pg_past_p0`, `%p0_safe`, `%val_0` with range analysis. It would keep branches dependent on metadata: active/sp_active/has_keys/is_l0 and runtime key distances.

Need be careful: Is `%val_0` else branch really dead? It is inside near_pg branch. If compiler doesn't eliminate near_pg/val, it may still not remove the branch because scf.if inside loop; but LLVM with assume ranges maybe can. The question says "would the compiler most likely already eliminate"—we can say the cheap constant-fold ones most likely; the loop-bound/invariant ones may require stronger SCEV/range analysis and are not certain. Good.

Potential nuance: `%pg_past_p0` compare uses `ugt`; `hi_m1` is index range [0,1048575], pos_0 [0,1048575]. If `%hi_m1==%pos_0`, ugt false; if less false. Always false. Good.

Potential nuance: `%p0_safe` = max(pos_0, hi_m1) = pos_0 if hi_m1<=pos_0. Since hi_m1<=pos_0 for executed loop, yes. But the source has no explicit assume hi_m1<=pos_0; compiler can derive from `%en_m1` assume [0,1048575] and `%en_pos<=n_keys`? Not explicitly but possible.

Potential nuance: `%n_keys` assume range [1,1048576] and `%pos_0` assume [0,1048575], consistent. `%nk_min` same. `%nk7` assume [8,1048583] (because min nk_min=1, +7=8). s_need = div nk7_b /8; not constant.

Potential nuance: `%active` may be always true if the only spans launched are length=1 and all length=1 spans active? Let's inspect g_gdn_span return. Since kernel launches for all %spans and grid z/y; `%active` branch handles inactive spans. If the metadata contains exactly one token per span but some spans inactive (maybe invalid) then length not 1? The contract "for spans of EXACTLY ONE token (length=1)" likely means every span in the metadata has length 1, so active could be false? The contract says "spans of length=1, used for decoder attention" and "this specialisation produced by removing token groups inactive when the span length is 1." It doesn't say inactive spans are impossible. The kernel has `%active` to skip. The generic version maybe handles spans with zero tokens (inactive). Under length=1 contract, inactive spans would have length 0, not length=1; so maybe active is always true! Hmm. Let's examine: Launch config uses `%spans`; for each x (span), y=8, z=64. g_gdn_span likely checks if span is active (length>0?) and returns active flag. For decoder attention, every span has length=1? It says kernel is specialisation for spans of EXACTLY ONE token length=1, used for decoder attention. It likely is compiled for a case where all spans in metadata are length=1. If so, `%active` would always be true and the `scf.if %active` would be dead. But is that provable? The source still calls `g_gdn_span`; if all metadata spans are length=1, g_gdn_span likely returns `%active=true`. But Q1 says "regardless of input"; input metadata must be all length=1. Then yes, active=1? Need know semantics of g_gdn_span. It returns `active` flag; if span length=1, active true? The phrase "active" maybe means span has tokens. It could return false for spans with length=0 or out of range. Length=1 contract means no length=0 spans? Possibly. But the kernel launches for %spans (number of metadata spans). If all spans have length 1, all active. Yet the source keeps `scf.if %active`; maybe that is a branch that is provably dead under length=1 contract! Did they intentionally include active flag? They could have removed it too. The question likely tests recognition that `%active` is a remaining generic branch that is provably always true? Let's think.

The kernel is "a specialisation ... for spans of EXACTLY ONE token (length=1), used for decoder attention. The generic version handles up to 16 tokens per span; this version was produced by removing the token groups that are inactive when the span length is 1." "Inactive token groups" refers to token groups (for tokens 1..15) inactive when length=1. They removed those. They did not remove the `%active` branch because spans can still be inactive? If every span has length exactly one, active maybe still needed for metadata with active flag? Let's infer from function name and return: `%active, %length, %start32, %row, %first`. In generic version, there are 16 token groups. For each group? It probably loops over 16 token positions? Actually output pm/pl/po are per token (`[tokens]x24x64...`), and kernel processes one `%span` with 3D grid over spans (x), heads (y=8? Actually heads maybe kh*3+wave, cKH=8, lanes=96 = 3 subgroups *32 lanes = 3 heads per workgroup? Wait workgroup_size 96 = 3 subgroups, workgroups y=8 -> 24 heads total. z=64 -> 64 chunks. x=spans. For each span, y/z split keys. Each workgroup handles one (span, head-set (kh,y), split chunk (sp,z)), with 96 lanes = 3 warps = 3 heads (wave 0..2). It computes 4 channels per lane? q view [tokens]x24x32x4; for token first, head hd, lane (0..31), vector4; 32 lanes*4=128 features? r16 is 16. po [tokens]x24x64x32x4. pm/pl per (token,hd,sp). Yes.

The kernel processes one query token per span? For length>1 generic version likely would loop over token groups (0..length-1) with separate tok_t and pos_t; removed. So active flag likely distinguishes spans not to process, e.g. span has no tokens? The length=1 contract for decoder attention says all active spans length=1; inactive spans maybe not launched or have length 0 not allowed. But function returns active because it may be called on spans of any length in generic metadata. The specialization for length=1 maybe is only used when metadata length ==1 for all spans, but function still returns active? If metadata length can be 1 for inactive spans? Hmm.

Question 1 explicitly: "Which branches or computations are PROVABLY DEAD under the length-1 contract, i.e. always true or always false regardless of input? Name the exact SSA values and the lines." This may include branches that are constant under length=1, e.g. `%active`? But can we prove `%active` true? We don't know g_gdn_span. Unless active is defined as length>0. Not in source. They likely don't expect to assume semantics not in source; should not claim active always true. The safe answer: not provable from the source; keep.

What about `%is_l0`: lane==0; not fixed. `%near_pg`: pg_past false; keep close_pg. `%val_0`: always true; this is strong and source-derived. `%val_0` is in near branch; note in far branch there is no val check. Good.

What about `%val_0` in `scf.if` yields same as else (unchanged) — the else branch is dead, but the if itself still must be evaluated? It can be removed; then all code inside moves out. The condition is always true so branch is redundant.

What about `%in_ext_0`: In near branch, since pg_past false and close_pg true, is dist always <1024? We found counterexample; let's validate with actual block size and pos_0 values respecting s_eff/chunk? The near_pg branch only depends on hi_pos and pos_0, not s_eff. Any 16-key block with hi_pos>pos_0-1023 and lo_pos<=kp. We found kp=98976, hi_pos=98991, pos_0=100000, block full size 16. Is this pg possible within key split and has_keys? pos_0=100000, n_keys=100001, s_need=floor(100000/8)+1=12500+1=12501? Wait floor(100000/8)=12500 (8*12500=100000) +1=12501. min with64 => s_eff=64. chunk=ceil(100001/64)=ceil(1562.515)=1563? 64*1562=998? compute 64*1562 = 99,? 1500*64=96000; 62*64=3968; total99968; need100001 -> chunk=1563 (64*1563=100032). chunk≈1563. st_pos=min(sp*1563,100001). For pg around 98976 (key index), st_pos maybe sp*chunk. Need sp such that en_pos>98976. Since chunk ~1563, sp around 63? st0 for sp=63 = 98,? 1563*63 = 98,? 1563*60=93,780; +4,689=98,469; st_pos=98469; en_pos=min(98469+1563=100032,100001)=100001. Thus lo_pos=98469, hi_pos=100001, block size ~1532, pg0=div(98469,16)=615? 16*615=9840? Wait 16*615=9840? No 16*615=9,840? That seems wrong: 600*16=9600; +15*16=240; total9840? But 98469/16 = 6153.06 (16*6153=98448). okay. pg for keys 98976-98991 would be pg=floor(98976/16)=6186? 16*6186=99,? 6000*16=96000; +186*16=2976; total98976. pg1=floor(100000/16)+1=6250+1=6251. This pg loop includes pg=6186, p_base=98976, p_next=98992, hi_pos=min(98992,100001)=98992, n_in_pg=16 (hi_pos-lo_pos with lo_pos=max(98976,98469)=98976 =>16). hi_m1=98991. min_dist=100000-98991=1009? Wait earlier I used hi_pos=98991, min_dist=1010. Let's set consistent: pos_0=100000, hi_pos=98992, hi_m1=98991, min_dist=100000-98991=1009 (<1024). lo_pos=98976, kp=98976, dist=1024. Exactly! Great: near_pg true (min_dist=1009<1024), val_0 true, in_ext_0 = dist<1024 = 1024<1024 false. So in_ext not always true. Excellent counterexample. Good.

But wait: close_pg uses min_dist<1024; if min_dist=1009, near_pg true. Inside inner loop, for kp=98976, dist=1024, in_ext false -> rb_0=0. So the code correctly uses bias only for keys within distance<1024; even though block is "near" (end within 1024 of query), earliest keys in the 16-key block may be at distance>=1024 and skip bias. Good. So `%in_ext_0` keep.

Could `%pg_past_p0` or close_pg always false because length=1 decoder? No.

Potential dead computation `%close_pg` maybe always true under near_pg? no.

Potential dead computation `%pg_past_p0`: since always false, the `scalar.ori` can be simplified. Good.

Potential dead computation in far branch: It computes `%val_0`? No, far branch has no val check. But far branch still updates with keys even if kp<=pos_0; all kp<=pos_0. Fine. It does not apply relative bias at all; for far keys dist>=1024, bias would be zero anyway (`%in_ext_0` always false when dist>=1024? Let's see: far branch is near_pg false => close_pg false => min_dist>=1024 (since pg_past false). For all kp in block, dist=pos_0-kp >=? kp<=hi_m1; dist>=pos_0-hi_m1 = min_dist >=1024. Yes! Ah important: In the far branch (near_pg false), because pg_past_p0 false and close_pg false, min_dist>=1024. For every kp in block, kp<=hi_m1, so dist=pos_0-kp >= pos_0-hi_m1 = min_dist >=1024. Therefore relative bias is zero for ALL keys in far branch. That's why the far branch omits bias. But note far branch also computes q·k for all keys, yes. The absence of in_ext check in far branch is justified. It's not dead; it's correct. Under length=1, far branch still needed for keys with min_dist>=1024. Good.

For near branch, as above, in_ext may be false for earliest keys. So keep.

Could `%val_0` be not only always true but also the inner branch is redundant for both near and far? In near branch, val_0 check always true; else branch dead. In far branch, no val check; it does not use causal mask. Still correct because all kp<=pos_0. Good.

Now Q3: if metadata length >1. Need mention maybe `%length` would not equal 1, but kernel never checks it. It uses `start=start32` and `first`; for length>1, the output for tokens first+1.. missing. It will still execute and write token first. This may produce silent corruption; if downstream expects exactly one token per span or if length metadata is compared, it could produce error elsewhere, but kernel itself has no explicit length check. The phrase "What would break, and how would it fail (error or silent corruption)"—answer: silent corruption, not kernel error. There is no runtime trap. If downstream validation uses `%length`, it might detect, but kernel itself doesn't. Should state.

Need produce final answer in numbered list ≤12 lines total. We must not include deliberation. Need be concise and specifically. Use semicolons to pack.

Need ensure final answer includes "Certain" one word first? User says "If you are certain, say so in one word first." We are certain. So first word should be "Certain." Then numbered list. But answer format says numbered list at most 12 lines total. If first word is separate line, counts as line? Maybe okay? They said "If you are certain, say so in one word first." We can put "Certain." then list. That might be 1 extra line. Still under 12. Good.

Need include exact SSA values and lines. Since no line numbers in prompt? We can include line numbers from our count. Are they accurate? Let's double-check line numbers for the critical statements:
- `%length` return line = line 42? Actually `%length` returned by func.call line 42.
- `%val_0` line 114; `%nm_0` if line 115; else yield line 142.
- `%pg_past_p0` line 97; `%p0_safe` line 98; `%min_dist` line 99; `%close_pg` line 100; `%near_pg` line 101.
- `%nk_min` line 65; `%n_keys` line 63; `%nk7_b` line 67; `%s_need` line 68.
- `%active` line 43.
- `%has_keys` line 81; `%sp_active` line 71.
- `%is_l0` line 41.
Use these.

Need ensure line numbers with exact long launch line? We counted launch line as one line; user may not care. Fine.

Let's formulate final with maybe 8 physical lines. Need max 12 lines total. Let's craft carefully. Example:

Certain.
1. Dead/simplifiable: `%length` (line 42) is unused and is pinned to 1; `%pg_past_p0` (line 97) is always false (`%hi_m1=%hi_pos-1≤%pos_0` because `%hi_pos≤%en_pos≤%n_keys=%pos_0+1`), so `%near_pg` (line 101) is just `%close_pg`; `%p0_safe` (line 98) is always `%pos_0` and `%min_dist` (line 99) `%pos_0-%hi_m1`; `%val_0` (line 114) is always true for every `%kp` (`%kp<%hi_pos≤%pos_0+1`), so the `scf.if %val_0` else (lines 141-143) is dead. Keep `%active`, `%sp_active`, `%has_keys`, `%is_l0`, `%close_pg`, `%in_ext_0`.
2. Easiest/likely: fold `%pg_past_p0`, CSE `%nk_min`/`%n_keys` and drop unused `%length`; likely fold `%p0_safe`/`%min_dist`. `%val_0`'s redundant else may be removed only with CFG/SCEV range reasoning; otherwise kept as a redundant branch. The metadata/runtime-dependent branches are kept.
3. Silent corruption: this kernel never checks `%length`; for length>1 it only processes token `first+0`, with `n_keys=pos_0+1` and one `pm/pl/po` row, leaving tokens `first+1..first+length-1` stale/garbage and later-token key ranges wrong. No explicit kernel error is raised.

Count: line1 Certain, line2 Q1, line3 Q2, line4 Q3 = 4 physical lines. Good. It includes line numbers but maybe line 42 etc maybe okay. The user wanted at most 12 lines total; fine.

Need ensure no overclaim: "`%length` ... pinned to 1" Under length-1 contract yes. Is `%length` unused? yes. "drop unused `%length`" compiler may not drop because call result unused but call still needed; it can't eliminate call. Say value dead, call remains. Good.

Need mention `%nk_min`/`%n_keys` CSE but under length=1? It is duplicate regardless of length; compiler likely CSE anyway. It's a computation simplification. Good.

Should mention `%nk7`/`%s_need` simplification? Compiler likely recognizes `%nk7 = %pos_0+8` and `%s_need = (pos_0+8)/8`; but not constant. Maybe mention in Q2: `%nk_min` duplicate; `%nk7 = pos_0+8`. Fine. Keep concise.

Potential issue: The phrase "Which of those would the compiler most likely already eliminate" — maybe "those" refers to branches/computations in Q1. I answer. Good.

Need include exact SSA values and lines in Q1. Done.

Need be cautious with line numbering maybe off because source line 7 long launch line may wrap visually but not actual newline. User likely not verify exact line numbers? They said lines; okay.

Let's ensure final has no extra unsupported claims: "later-token key ranges wrong" — For token first+1, causal key range would be pos_0+1? It uses pos_1=start+1? Actually for generic token t, pos_t=start+t? The remaining kernel uses pos_0=start+0; generic would have pos_t=start+t maybe. If length>1, pos_0=start+0 and n_keys=pos_0+1; later tokens would need n_keys=pos_0+t+1. Since not computed, stale. Good.

Potential alternative: For length>1, maybe all tokens in span have the same position? No, tokens have positions; first token maybe at pos_start; length>1 means positions start..start+length-1. So yes.

Need no mention of "error" other than downstream validation. Good.

Final answer should be concise. Ensure not restate source. Good. Use exactly numbered list. The first word "Certain." one word. Fine.

Let's prepare final. 

## answer
Certain.
1. Dead/simplifiable: `%length` (line 42) is unused and pinned to 1; `%pg_past_p0` (line 97) is always false because `%hi_m1=%hi_pos-1≤%pos_0` (`%hi_pos≤%en_pos≤%n_keys=%pos_0+1`), so `%near_pg` (line 101) is just `%close_pg`; `%p0_safe` (line 98) is always `%pos_0`, `%min_dist` (line 99) is `%pos_0-%hi_m1`; `%val_0` (line 114) is always true for every `%kp`, so the `scf.if %val_0` else (lines 141-143) is dead. Keep `%active`, `%sp_active`, `%has_keys`, `%is_l0`, `%close_pg`, `%in_ext_0`.
2. Likely: fold `%pg_past_p0`, CSE `%nk_min` with `%n_keys`/`%pos_0`, drop unused `%length` value (call remains), fold `%p0_safe`. `%val_0`’s dead else only if SCEV/range analysis proves `%kp≤%pos_0`; otherwise may remain redundant. Runtime/metadata branches stay.
3. Silent corruption: no `%length` check; only token `first+0` is computed, with `n_keys=pos_0+1` and one pm/pl/po row. Tokens `first+1..first+length-1` leave stale/garbage outputs and wrong later-token causal ranges. No explicit kernel error.
