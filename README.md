# NPS_ICML

## Installation
The code runs on Python 3.11 with PyTorch 2.x. It was originally written for Python 3.6 and PyTorch 1.6.

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists the direct dependencies with minimum versions. `requirements.lock` pins exact
versions for Linux x86_64 with CUDA 12.8 (PyTorch 2.11), which is what the GPU results below were
produced with. To install from it:

```
pip install -r requirements.lock
# or, with uv (the flag lets it take CUDA packages from both PyPI and the PyTorch index):
uv pip install -r requirements.lock --index-strategy unsafe-best-match
```

Blackwell GPUs (for example the RTX PRO 4500 or RTX 50 series) need PyTorch 2.7 or newer built for CUDA 12.8.

### Choosing a device
All run scripts read a `DEVICE` environment variable: `auto` (default: CUDA, then Apple MPS, then CPU),
`cuda`, `mps` or `cpu`. Naming a device that isn't available is an error instead of a silent fallback.
The Python entry points take the same value as `--device`.

```
DEVICE=cuda sh runner.sh 3 32 64 3
```

`EPOCHS` overrides the number of epochs in `runner.sh` and `run.sh` (default 100). Note that
`main.py` trains `range(1, epochs)`, so the default gives 99 epochs.

On macOS, data loading runs in the main process (worker processes can't be forked there); on Linux it
uses 4 workers. Pass `--num_workers` to the Python scripts to override this.

## Arithmetic Task
Run the following command from the `synthetic` folder.
```
sh runner.sh num_rules rule_emb_dim embed_dim seed

num_rules: Number of rules to use. Should always be 3 as there are 3 operations: {addition, subtraction, multiplication}.
rule_emb_dim: Rule embedding dimension.
embed_dim: Dimension to which the numbers are encoded to.

```

To reproduce the experiments in the paper:
```
sh runner.sh 3 32 64 3
```

Expected output:

```
0 : {'addition': 16640, 'subtraction': 0, 'multiplication': 0}
2 : {'addition': 0, 'subtraction': 0, 'multiplication': 16501}
1 : {'addition': 0, 'subtraction': 16856, 'multiplication': 0}
```
Here we can see that the rules have been completely segregated. rule number 0 is solely used for the addition operation, rule number 2 is solely used for the multiplication operation, and rule number 1 is solely used for the subtraction operation. You should also see a best eval mse of about:
```
best_eval_mse:tensor(0.0005, device='cuda:0')
```
Depending on the seed as well as the environment in which the code is run, the best eval mse may vary but should be somewhere around the above number. Below we show best eval mse for 3 different seeds:
```
(1) best_eval_mse:tensor(0.0005, device='cuda:0')
(2) best_eval_mse:tensor(0.0004, device='cuda:0')
(3) best_eval_mse:tensor(0.0006, device='cuda:0')
```

To evaluate the model on multiple sequence lengths:
```
sh eval_runner.sh num_rules rule_emb_dim embed_dim seed
```
This will run the saved model corresponding to the args provided.

To train and evaluate the model presented in the paper run:
```
sh runner.sh 3 32 64 3
sh eval_runner.sh 3 32 64 3
```

The output of eval_runner.sh should be as follows:
```
FINAL RESULTS ACROSS VARIOUS SEQUENCE LENGTHS
	SEQUENCE LENGTH	|	MSE
	      10        |	0.0003
	      20        |	0.0005
	      30        |	0.0008
	      40        |	0.0014
	      50        |	0.0018
```

## MNIST Transformation Task

Run the following command from the `MNIST` folder. MNIST is downloaded to `data/` at the repository root on the first run.

```
sh run.sh seed
```
Expected output:
After a few epochs a complete segregation of rules should be observed in the following manner:
```
rotate_left : {0: 0, 1: 0, 2: 0, 3: 4981}
translate_up : {0: 0, 1: 4950, 2: 0, 3: 0}
rotate_right : {0: 0, 1: 0, 2: 5030, 3: 0}
translate_down : {0: 5039, 1: 0, 2: 0, 3: 0}

```

The above snippet indicates that rule number 3 is solely being used for the rotate left transformation, rule number 1 is being used for translate up, rule number 2 is being used for rotate right, and rule number 0 is being used for translate down. Hence a complete segregation is observed.

These are the rule statistics printed after each test pass. The statistics printed during training are
keyed by the first letter of each transformation (`t`, `r`) and can be ignored.

`run.sh` passes the seed to `run_crl.py`, but the script doesn't apply it: the PyTorch seed is fixed at 0,
so runs with different seeds start from the same weights and data.

## Checking results

The `scripts/` folder has tools for checking a setup and comparing runs with the results above. Each can
be run from any directory and writes its outputs outside the repository's source folders.

| Script | What it does |
|---|---|
| `scripts/smoke_test.sh` | Runs one epoch of each task plus the evaluation script in a temporary directory, to check that everything runs (about 3 minutes on an Apple M4) |
| `scripts/verify.sh` | Trains both tasks for each seed in `SEEDS` (default `1 2 3`) in parallel, then checks every log. MNIST runs `MNIST_EPOCHS` epochs (default 20). Outputs go to `runs/` |
| `scripts/check_results.py` | Checks a single log for rule separation and MSE against the numbers above: `python scripts/check_results.py {arith-train,arith-eval,mnist} <log>` |
| `scripts/fetch_results.sh` | Copies `runs/` back from a remote GPU machine over SSH. Reads the address from `.pod.env` (see `.pod.env.example`) |

```
DEVICE=cuda scripts/smoke_test.sh
DEVICE=cuda scripts/verify.sh
```

### Results with PyTorch 2.11

One run of `verify.sh` on an NVIDIA RTX PRO 4500 (torch 2.11.0+cu128, seeds 1-3, 26 minutes in total):

| Task | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Arithmetic: rules separated | yes | yes | no |
| Arithmetic: best_eval_mse | 0.0006 | 0.0010 | 0.0037 |
| Arithmetic: eval MSE at length 10 / 50 | 0.0002 / 0.0034 | 0.0003 / 0.0063 | 0.0008 / 0.0157 |
| MNIST (20 epochs): rules separated | yes, after 2 epochs | no (both rotations share a rule) | yes, after 2 epochs |

All three arithmetic seeds separated the rules during training. Seed 3 then diverged at epoch 52 (its
training loss jumped about 1000x within one epoch) and ended with every operation on one rule. Exact
numbers aren't expected to match the original environment, since random number streams and GPU kernels
differ between PyTorch versions. Results vary between seeds, so run several.
