import os

DATA = os.environ.get("BRACEID_DATA", "data")                       # the records and models of the two structures
DERIVED = os.environ.get("BRACEID_DERIVED", f"{DATA}/derived")      # identified records and training samples
RESULTS = os.environ.get("BRACEID_RESULTS", "results")              # weights, samples and scores
MODEL = "Qwen/Qwen2.5-0.5B"

# pretraining in two epochs over the 3,000,000 training samples of the population, the second from the best weights of
# the first; batches of 32 in four micro-batches, a fraction eps of the previous tokens moved to a neighboring bin, six
# checks of the loss on the first n_val validation samples per epoch
EPOCH = dict(batch=32, accum=4, eps=0.2, warm=200, checks=6, n_val=1000)
PRETRAIN = {"parent-e1": dict(EPOCH, seed=0, lr_lora=2e-4, lr_other=1e-3, init=None),
            "parent-e2": dict(EPOCH, seed=1, lr_lora=1e-4, lr_other=5e-4, init="parent-e1")}
# fine-tuning of parent-e2 for each structure with three random seeds (ubc-s0, ..., lumo-s2). w_c: weight of the
# stiffness correction factors in the loss; p_mask: fraction of the samples whose change in the modes is masked in all
# tokens except in the damage indicators. The first tenth of the samples is used for validation, and its loss every
# `every` steps decides the kept weights
FINETUNE = dict(init="parent-e2", n=30_000, steps=3000, batch=16, lr_lora=1e-4, lr_other=3e-4, lr_skip=1e-3, eps=0.2,
                w_c=0.1, p_mask=0.5, warm=50, every=250)
