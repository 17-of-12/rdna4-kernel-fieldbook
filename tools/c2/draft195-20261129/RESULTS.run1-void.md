# draft195 window results (2026-11-29)

- started: 2026-11-30T00:26:19Z  finished: 2026-11-30T00:27:43Z  duration: 0.023 h
- verdict: **VOID** — G2_KLARM_FAIL: G2_KLARM_FAIL: rc=1 in timeout 900 /usr/bin/python3 [user-home][user-home]/draft195/tools/kl_arm.py patch --base-pkg [deploy-root]/Inkling-2-Mini-fp8kv --a…:  <module>
    _spec.loader.exec_module(klps)
    ~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^
  File "<frozen importlib._bootstrap_external>", line 755, in exec_module
  File "<frozen importlib._bootstrap_external>", line 892, in get_code
  File "<frozen importlib._bootstrap_external>", line 950, in get_data
FileNotFoundError: [Errno 2] No such file or directory: '[user-home][user-home]/draft195/tools/kl-patch-seq.py'
  | RESTORE ALSO FAILED: G5_RESTORE_VERIFY_FAILED: completion probe returned empty text
- restore verified: False


## Void reason

G2_KLARM_FAIL: G2_KLARM_FAIL: rc=1 in timeout 900 /usr/bin/python3 [user-home][user-home]/draft195/tools/kl_arm.py patch --base-pkg [deploy-root]/Inkling-2-Mini-fp8kv --a…:  <module>
    _spec.loader.exec_module(klps)
    ~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^
  File "<frozen importlib._bootstrap_external>", line 755, in exec_module
  File "<frozen importlib._bootstrap_external>", line 892, in get_code
  File "<frozen importlib._bootstrap_external>", line 950, in get_data
FileNotFoundError: [Errno 2] No such file or directory: '[user-home][user-home]/draft195/tools/kl-patch-seq.py'
  | RESTORE ALSO FAILED: G5_RESTORE_VERIFY_FAILED: completion probe returned empty text

Rollback state: production restored + hash-verified (final state = production)
