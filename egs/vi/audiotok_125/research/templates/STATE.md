# STATE (source of truth between ticks; rewrite it at the end of every tick)

- tick: 0  (last update: <date>)
- phase: P0  (see `python3 research/status.py` for time left)
- branch: <autoresearch/tag>, best commit: <sha> (= HEAD of the branch)
- best flags (research/config.sh EXTRA_FLAGS): --tokenizer-downsample 2 --tokenizer-downsample-kernel 2 --tokenizer-left-context 64 --tokenizer-num-layers 2 --tokenizer-heads 8 --fsq-levels 8,5,5,5

## Best per level
| level | job | dev_wer | commit | extra | note |
|---|---|---|---|---|---|
| L1 | - | - | - | - | B0 not measured yet |
| L2 | - | - | - | - | |
| L3 | - | - | - | - | |

## P0 checklist
- [ ] TARGET25 curve EVAL job submitted / recorded (epochs 4,6,8,10,20)
- [ ] L1 B0 seeds 42/43/44 submitted / recorded
- [ ] L1 R25-proxy submitted / recorded
- [ ] L2 B0 (2 seeds, parents = L1 B0 s42/s43) submitted / recorded
- [ ] L2 B0 l2_mode=s1s2s3 submitted / recorded
- [ ] PROXY_BATCHES / L2_BATCHES calibrated (train_seconds ~30 / ~45 min)
- [ ] constants written to prepare_research.py and committed ("freeze constants")

## In flight (job -> idea, level, parent)
- none

## Next ideas (top 5, current phase)
1. ...

## Rank check (L1 vs L2)
- not done yet

## Blacklist (ideas that crashed twice or violate rules)
- none

## Open hypotheses / notes
- none
