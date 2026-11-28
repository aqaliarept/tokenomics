# Task 1.1 early-check probe (2026-11-28). Run from /srv/research/tokenomics/tokenomics:
#   ../.venv/bin/python ../openspec/changes/add-signal-by-term/notes/1.1-probe.py even_split proportional makeable_split random mww_keyed
from __future__ import annotations
import sys
from collections import defaultdict
sys.path.insert(0, "tests")
from tokenomics.train import m6_imitation as im
from tokenomics.eval.baselines import producing_policy
from tokenomics.eval.routing_audit import ordering_policy
from tokenomics.eval.runner import run_episode
from pathlib import Path
TRAINING = Path("../experiments/EXP-0058-es-gradient-probe/bar")
ts, train, _ = im._training(str(TRAINING))
for orderer in sys.argv[1:]:
  for wi in range(3):
      job = im._jobs(ts, train[wi:wi+1], "x", (0,), 12)[0]
      env = im._episode_env(job)
      rows = []
      orig_reset = env.reset
      def reset(*a, **k):
          out = orig_reset(*a, **k)
          sysm = env.system; oc = sysm.complete_cycle
          def cc():
              r = oc(); rows.append(r); return r
          sysm.complete_cycle = cc
          return out
      env.reset = reset
      run_episode(env, producing_policy(im.BASE_PRODUCER), ordering_policy(orderer), seed=job["episode"], action_seed=None)
      ledger = defaultdict(lambda: defaultdict(int)); done_cycle = {}
      stats = defaultdict(int)
      for t, r in enumerate(rows):
          naive = sum(b.quantity for b in r.bid_outcomes if b.order_kind == "consumer" and b.outcome == "completed")
          for b in r.bid_outcomes:
              if b.order_kind == "consumer" and b.outcome == "completed":
                  ledger[b.order_id][b.producer_id] += b.quantity; done_cycle.setdefault(b.order_id, {})[b.producer_id] = t
          led = 0
          for res in r.order_resolutions:
              if res.order_kind != "consumer": continue
              got = sum(ledger[res.order_id].values())
              assert got == res.completed_qty, (res, got)
              if res.completed:
                  led += res.quantity
                  assert got == res.quantity
                  if len(ledger[res.order_id]) > 1: stats["split_completed"] += 1
                  if any(c != t for c in done_cycle.get(res.order_id, {}).values()): stats["subs_earlier_cycle"] += 1
              elif got > 0: stats["rejected_with_partial_units"] += got
          stats["cycles_naive_ne_units"] += int(naive != r.consumer_completed_units)
          assert led == r.consumer_completed_units, (t, led, r.consumer_completed_units)
      print(orderer, wi, len(rows), dict(stats), "units", sum(r.consumer_completed_units for r in rows))
