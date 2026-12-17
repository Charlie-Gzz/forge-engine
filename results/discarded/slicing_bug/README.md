# Discarded: load levels did not offer the intended rate

These results were produced before a load-generator bug was fixed (2026-12-11, about 02:40 UTC).
`level_slice` divided trace arrival times by the target rate, which kept each trace stretch's local
density, so the offered load differed from the target (a step meant as 8.5 req/s offered 1.4 req/s;
the step that set chat capacity at 16.8 req/s actually offered 13.8). Every probe step and the first
three suite points (vLLM defaults, chat, run 1) used the bug. They are kept here for the record and are
not used in any result. The fix and the rerun are described in docs/METHOD.md (section 3, change 1).
