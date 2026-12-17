# Discarded: second capacity probe (exact rate per 80 s span, not per window)

After the first fix, each level offered the exact target rate over its whole 80 s span, but a trace
burst could still land in the 20 s warm-up and leave the measured 60 s window light (a step meant as
5.7 req/s offered 2.2 req/s in the measured window). The warm-up and measured windows are now sliced
separately (docs/METHOD.md, section 3, change 1). This probe was stopped partway (chat done:
C = 17.62 req/s; no-sharing in progress) and is not used.
