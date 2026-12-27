# Brace-level damage identification with a generative model trained on simulations

Code and trained weights of a generative method that identifies individual damaged braces of a structure from its
measured modes. The method learns the relation between damage and modes from simulations alone and takes the healthy
state from measurements:

- The generative model has a pretrained language model as its backbone (Qwen2.5-0.5B with LoRA). It is pretrained on
  simulated frames of different sizes and then fine-tuned on simulations of the monitored structure with modeling and
  sensor errors.
- For every brace, damage indicators compare the measured change in the modes with the change that the removal of this
  brace would cause in the measured healthy modes.
- From the modes and the damage indicators, the model draws samples of the damage scenario. The damage probability of a
  brace is the fraction of samples in which it is damaged.

![Overview of the method](figures/overview.png)

(a) Pretraining on simulated frames, (b) fine-tuning on simulations of the monitored structure and (c) identification
from measured records.

## Layout

```
braceid/
  indicators.py      damage indicators of the members: the measured changes against the effect of each removal
  features.py        input sequence: text prompt, mode tokens, mode shape tokens and member tokens
  model.py           the language model with LoRA, the new layers, the output layer and the skip connection
  train.py           pretraining on the population of simulated frames
  finetune.py        fine-tuning of the pretrained model for one structure
  sample.py          samples of the damage scenario for the measured records
  evaluate.py        damage probabilities and results
  simulate.py        training samples of the pretraining and of the fine-tuning
  frames.py          simulated frames, deviations of the actual structure from its nominal model, damage scenarios
  fem.py             space-frame finite elements
  modal_id.py        cross-spectra, frequency domain decomposition, the two sets of modes
  real.py            nominal models, sensors and measured records of the two benchmark structures
  lumo_records.json  the 596 records of the tower and their median temperatures
  config.py          locations and training settings
scripts/             the commands below
```

## Requirements

Python 3.11 and a CUDA GPU. `requirements.txt` pins the versions this code was run with:

```bash
conda create -n braceid python=3.11
conda activate braceid
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

All commands run from the root of this repository. The locations are environment variables:

```bash
export BRACEID_DATA=data                  # records and models of the two structures
export BRACEID_DERIVED=data/derived       # identified records and training samples
export BRACEID_RESULTS=results            # weights, samples and scores
export PYTHONPATH=$PWD
```

The base model Qwen/Qwen2.5-0.5B is downloaded from Hugging Face by transformers.

## Weights

```bash
bash scripts/download_weights.sh
```

downloads the pretrained model (`parent-e2`) and the six models fine-tuned from it (`ubc-s0` to `ubc-s2` for the frame,
`lumo-s0` to `lumo-s2` for the tower) from the [release](https://github.com/PHM-Yeowu/BraceID/releases/tag/v1.0) of
this repository, 144 MB each.

## Data

Both data sets are public. The code needs these files:

- [IASC-ASCE benchmark](https://doi.org/10.4231/d3q52fc7t) (DesignSafe PRJ-6393): the analytical model
  `Files_bldg_shm_ana1/DataGen/cal_model.m` and the records `Hammer.zip`, `Shaker.zip` and `Ambient.zip` of
  `files_bldg_shm_exp2`
- [LUMO data set](https://doi.org/10.25835/0027803) of Leibniz University Hannover: the Abaqus model
  `lumo_fem_healthy.inp`, the exemplary datasets `exemplary_datasets_dam{3,4,6}_{111,010}.zip` and the 596 records of
  10 min that `braceid/lumo_records.json` lists (43 GB, monthly archives of April to July 2021)

With the first two downloads in any folder structure and the 596 records in a folder of their own:

```bash
bash scripts/prepare_data.sh PATH/TO/PRJ-6393 PATH/TO/LUMO PATH/TO/RECORDS
```

identifies the modes of the records and writes the sets of tests to `$BRACEID_DERIVED/tests`. A test holds the nominal
model, the modes of a healthy and of a current state and the removed braces.

## Identification of the measured records

```bash
bash scripts/test.sh
```

draws the samples of the six fine-tuned models and evaluates every brace individually. A removed brace with a damage
probability of at least 0.5 is detected, and an undamaged brace with a probability of at least 0.5 is a false alarm. The
damage of a test is correctly localized when its n removed braces have the n highest damage probabilities, and the
localization accuracy counts these tests. AP is the average precision over all braces of a set.

| Set | Records | Detected | False alarms | Localization accuracy | AP |
|---|---|---|---|---|---|
| `ubc` | frame, one record of Configurations 2 to 6 (hammer, shaker, ambient) | 46/51 | 4/429 | 13/15 | 0.979 |
| `ubc-mirror` | the same records, reflected about the plane of symmetry of the frame | 36/51 | 17/429 | 7/15 | 0.872 |
| `lumo-one` | tower, one record of 10 min with one brace removed | 247/299 | 13/18,538 | 275/299 | 0.944 |
| `lumo-three` | average of three such records | 90/99 | 3/6,138 | 95.5/99 | 0.983 |
| `lumo-six` | average of six such records | 42/48 | 0/2,976 | 47/48 | 0.996 |
| `lumo-cases` | exemplary datasets with one or three braces removed | 64/72 | 1/2,196 | 32.5/36 | 0.990 |
| `lumo-healthy` | records of the healthy tower | - | 3/6,237 | - | - |

These values were drawn on NVIDIA RTX 3090 GPUs. The samples depend on the seeds, on the batches, on the GPU and on the
number of BLAS threads, and other settings change a few decisions.

## Training

```bash
bash scripts/gen_population.sh 12        # 3,000,000 training samples of the pretraining, 12 CPU processes
bash scripts/pretrain.sh                 # two epochs, about 26 h each on one RTX 3090
bash scripts/gen_finetuning.sh 12        # 30,000 training samples of the fine-tuning for each structure
bash scripts/finetune.sh                 # the six fine-tuned models, 1.1 to 1.4 h each
```

A training sample of the pretraining takes about half a second of one CPU core, and the tokens of all samples take
67 GB. The samples of the fine-tuning take about 1 h for the frame and 5 h for the tower on 12 cores. With the
downloaded weights, the pretraining can be skipped. A quick test of the fine-tuning on 200 samples:

```bash
python -m braceid.simulate finetuning --structure ubc --n 200
python -m braceid.finetune --structure ubc --n 200 --steps 20 --every 10 --name quick
```

Simulations and GPU training are not bit-reproducible between machines, so retrained weights give slightly different
samples.

## Another structure

`braceid/real.py` shows what the method needs from a structure: the nominal model as a dict of nodes, members, supports
and masses (`ubc_frame`), the sensors (`ubc_sensors`) and the modes of a healthy and of a current record
(`ubc_tests`). With the structure added to `training_sample` in `braceid/simulate.py`, the pretrained model is
fine-tuned for it with `braceid.finetune`, and `braceid.sample` draws the samples for its records.

## Citation

```bibtex
@article{hwang2026brace,
  title  = {Brace-level damage identification of benchmark structures with a generative model trained on simulations},
  author = {Hwang, Mikyung and Choi, Minseok},
  year   = {2026}
}
```

The comparison methods and the ablations of the paper are available from the authors on request.

## License

MIT (`LICENSE`). The weights are derived from Qwen2.5-0.5B (Apache 2.0). The data sets are not redistributed here and
keep their own licenses: the IASC-ASCE benchmark data are released under the Open Data Commons Attribution License, and
the LUMO data set under the Creative Commons Attribution 3.0 License. The photograph in the figure is from the
IASC-ASCE benchmark data (DesignSafe PRJ-6393).
