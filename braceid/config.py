import os

DATA = os.environ.get("BRACEID_DATA", "data")                       # the records and models of the two structures
DERIVED = os.environ.get("BRACEID_DERIVED", f"{DATA}/derived")      # identified records and simulated problems
RESULTS = os.environ.get("BRACEID_RESULTS", "results")              # weights, candidates and scores
MODEL = "Qwen/Qwen2.5-0.5B"

# two passes of one epoch over the 3,000,000 problems of the population, the second from the best weights of the
# first; batches of 32 in four micro-batches, a share eps of the previous tokens moved to a neighboring bin, six
# checks of the NLL of the first n_val validation problems per pass
PASS = dict(batch=32, accum=4, eps=0.2, warm=200, checks=6, n_val=1000)
PRETRAIN = {"parent-e1": dict(PASS, seed=0, lr_lora=2e-4, lr_other=1e-3, init=None),
            "parent-e2": dict(PASS, seed=1, lr_lora=1e-4, lr_other=5e-4, init="parent-e1")}
# adaptation of parent-e2 to each structure with three seeds (ubc-s0, ..., lumo-s2). w_cal: weight of the calibration
# part of the loss; hide: share of the problems whose change is seen in the signatures only. The first tenth of the
# problems is held out, and its loss every `every` steps decides the kept weights
ADAPT = dict(init="parent-e2", n=30_000, steps=3000, batch=16, lr_lora=1e-4, lr_other=3e-4, lr_direct=1e-3, eps=0.2,
             w_cal=0.1, hide=0.5, warm=50, every=250)
