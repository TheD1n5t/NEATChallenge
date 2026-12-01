# The starter design, and the files of a submission

This folder is a small decoder that works. It passes every check of the challenge, from the training to the power
measurement, and its whole evaluation takes half an hour. Copy it, run it, then make it yours. It is not an entry
of the challenge and is not listed in the tables.

The second half of this page describes [the files of a submission](#the-files-of-a-submission) and
[how to submit](#how-to-submit).

## The design: a linear decoder

Each axis of the velocity is a weighted sum of the spikes of the 96 channels, smoothed by one leaky integrator. Per
4 ms bin and for each axis:

    acc = the sum of w[c] over the channels c that were active in the bin    (w: one signed 8-bit weight per channel)
    s   = s - (s >> K) + acc                                                 (K = 5: a memory of about 32 bins)
    out = s;   velocity = a * out + b                                        (a, b: the read-out constants)

| | indy_20160622_01 | indy_20160630_01 | indy_20170131_02 | mean |
|---|---|---|---|---|
| test R² | 0.457 | 0.316 | 0.451 | **0.408**, the score |
| average power, µW | 0.759 | 0.553 | 0.466 | **0.593** |
| clock cycles per bin | 22.8 | 16.5 | 13.9 | |

The layout has 7 963 standard cells on a die of 375 × 386 µm, at 50 % utilisation. The clock period is 200 ns, and
the clock stands still for the rest of each bin.

**Training.** For each session, a ridge regression from the leaky-integrated spikes of each channel to the velocity,
fitted on the training block in closed form. The leak K and the strength of the ridge are chosen on the validation
block. K is one value for the three sessions, because it is part of the circuit. The weights are rounded to 8 bits,
and a and b are fitted again on the outputs of the integer model, so that they fit the circuit. NumPy only, no random
numbers. Two lines of `pipeline/run_pipeline.sh` hold the maths libraries to the instructions of our computer, so that
other computers train the same weights ([FAQ.md](../FAQ.md#the-evaluation)). Keep them when you change the training.

**Circuit.** The words event, tick, image and configuration port are explained in
[`INTERFACE.md`](../INTERFACE.md) and in the [word list](../FAQ.md#words-used-in-this-repository). The 192 weights
of a session are flip-flops, written through the configuration port: word c holds the x weight of channel c in bits
7:0 and the y weight in bits 15:8. An event takes one clock cycle and adds the two
weights of its channel to two accumulators. The tick updates the two integrators, and the result is on the outputs in
the next cycle. Then the circuit releases `clk_req`, and the testbench stops the clock until the next bin.

| File | What it is for |
|---|---|
| `rtl/neat_decoder.v` | the circuit: one module with the ports of [`INTERFACE.md`](../INTERFACE.md) |
| `pipeline/run_pipeline.sh` | the two commands that we run, `train` and `generate`, and `all` for both |
| `pipeline/linear.py` | the decoder in Python: the features of the training and the integer model of the circuit |
| `pipeline/train.py` | chooses K and the strength of the ridge, fits the weights and the read-out constants |
| `pipeline/generate.py` | writes `rtl/gen/<session>/` and the read-out constants of a session into `submission.json` |
| `pipeline/score_model.py` | the R² of the integer model on the validation block, or on the test block with `--test`, in less than a second |
| `pipeline/check_bitexact.py` | compares the `out.txt` of a simulation with the integer model, bin by bin |
| `models/linear.json` | written by `train.py`: K, and for each session the weights and a, b |
| `rtl/gen/<session>/` | written by `generate.py`: `neat_config.vh` (K, the same for every session) and the image |
| `submission.json` | the description of the submission (below) |

## Run it

The commands run from the root of the challenge repository, after `source env/env.sh`, with the data prepared
(`data/make_all.sh`). The times are those of our computer.

**Train and score in Python** (Icarus Verilog and Python are enough up to here and for the next step):

```bash
cp -r submission_template mysub
mysub/pipeline/run_pipeline.sh all data/prepared                    # 17 s
"$NEAT_PYTHON" mysub/pipeline/score_model.py data/prepared          # under a second: mean validation R² 0.4337
"$NEAT_PYTHON" mysub/pipeline/score_model.py data/prepared --test   # mean test R² 0.4081, the score
```

The pipeline prints the validation R² for each leak K, chooses K = 5, and writes `rtl/gen/<session>/` and the
read-out constants in `submission.json`. They are the same as the ones you copied. `score_model.py` runs the integer
model on the validation block of each session, and on the test block with `--test`. Work in Python as long as you
can.

**Compare your ideas on the validation block.** Use the validation R² while you develop, and look at the test R²
rarely. The test labels are public, so nobody can stop you, and choosing among several trained models by their test
score is allowed ([RULES.md](../RULES.md), section 5).

**Confirm in the simulator**, one session at a time. The shortest test block first. For a first try in seconds,
put `200` after the output folder of `run_rtl.sh`: only the first 200 bins are simulated. The R² of 200 bins says
little (0.12 here), so look for `PASS` and `BIT-EXACT`.

```bash
S=indy_20170131_02
tb/run_rtl.sh mysub $S data/streams/$S/test_full.hex work/rtl_$S                       # 3 minutes
"$NEAT_PYTHON" tb/score.py mysub/submission.json $S data/prepared/$S.npz work/rtl_$S/out.txt
"$NEAT_PYTHON" mysub/pipeline/check_bitexact.py $S data/prepared/$S.npz work/rtl_$S/out.txt
```

The simulation prints `PASS: 52116 bins, real time met`, `score.py` prints
`R² 0.451 (x 0.416, y 0.486) over 52116 bins`, and `check_bitexact.py` prints `BIT-EXACT`: the circuit gives the
outputs of the integer model on every bin.

**The synthesis view, the layout and the power** need LibreLane and the PDK:

```bash
tb/run_rtl.sh mysub $S data/streams/$S/test_full.hex work/sv_$S --synth-view          # 4 minutes
cmp work/rtl_$S/out.txt work/sv_$S/out.txt && echo same
flow/harden.sh  mysub $S work/harden                                                  # 4 minutes
flow/measure.sh mysub $S work/harden/runs/accepted work/power_$S                      # 5 minutes
```

The synthesis view is the circuit as the synthesis tool reads your Verilog. It must give the same `out.txt`.
`harden.sh` places and routes the circuit and ends with `PASS` and `accepted after 4 min`.
`work/harden/harden.json` has the cells, the area and the timing at all nine corners. `measure.sh` simulates the
first 5000 test bins on the routed circuit and writes the average power to `work/power_$S/measure.json`
(`p_total_uW`, 0.466 µW for this session).

**Everything that we run, at once:**

```bash
evaluate/subm.py --check mysub             # seconds: mysub: valid
evaluate/regenerate.sh mysub work/regen    # under a minute: our retraining, every session identical
evaluate/evaluate.sh mysub work/eval       # 32 minutes: work/eval/report.md says eligible
```

| Step | Time on our computer |
|---|---|
| the pipeline | 17 s on one CPU thread, 1.3 GB of memory |
| simulation of a whole test block | 3 to 8 minutes per session |
| the same on the synthesis view | 4 to 10 minutes per session |
| place and route | 4 minutes |
| power of one session | 5 to 10 minutes |
| the whole evaluation | 32 minutes, 2 GB of memory at most |

## Make it yours

The starter design draws 0.6 of the 10 µW, and its score is 0.41 where the record is 0.73. So spend power on
accuracy first. The first four ideas raise R². The last one saves power, which you need once your design has grown.

- **More than one time constant.** Two or three integrators per axis, each with its own K and its own weights: a
  short memory and a long one. The baseline has three per axis.
- **A hidden layer.** A small layer of spiking neurons between the channels and the integrators, as in both
  baselines.
- **Training with gradients.** Replace the closed-form fit by gradient descent in PyTorch, with the rounding of the
  circuit in the forward pass, so that the weights fit the integer circuit. Train on the CPU with a fixed number of
  threads. With the two lines of the pipeline script, our computer can then train the same weights as yours, if
  yours has an Intel processor ([FAQ.md](../FAQ.md#the-evaluation)).
- **More training data.** Once K and the strength of the ridge are chosen, fit the weights on the training and
  validation blocks together.
- **A clock gate on the weights.** The 1 536 weight flip-flops take the clock in every cycle in which it runs,
  although they change only during the load. The flip-flops and their clock tree draw 0.48 of the 0.55 µW of
  indy_20160630_01 (`flow/tools/power_by_class.py`). Gate their clock with a `sky130_fd_sc_hd__dlclkp` cell, as the
  baselines do.

[`../TIPS.md`](../TIPS.md) has ten tips for the circuit and shows where the power of this design goes. The two
baselines in [`../submissions/`](../submissions/) show where this road leads.

## The files of a submission

```
mysub/
  submission.json          the description of the submission (the fields are below)
  rtl/                     the circuit: the same files for all sessions, top module neat_decoder
  rtl/gen/<session>/       written by your pipeline, one folder per session
  pipeline/                the code that trains and generates
  models/                  what your training stores for itself; we neither use nor keep it
  LICENSE                  an open licence of your choice (the name starts with LICENSE, LICENCE or COPYING)
  README.md or a PDF       the network, the circuit and what you learned (a PDF: two to four pages)
```

The evaluation uses and keeps `pipeline/`, `rtl/`, `submission.json`, the description and the licence file, and
nothing else of your repository. When these files are very large, we decide case by case how to keep them.

**`rtl/`** holds the Verilog that you write: synthesisable Verilog-2005 or SystemVerilog. Trained numbers do not
belong in these files. They belong in `rtl/gen/`, which your pipeline writes. We train your network again, and what
our run writes there is what counts.

**`rtl/gen/<session>/`** is where the simulation and the synthesis look for include files. It holds:

- `neat_weights.hex`, the image: the parameters of the session that the testbench loads through the configuration
  port, one `@address data` line per 32-bit word. It is empty for a design without loadable parameters. The file
  must be there, also when it is empty;
- `neat_config.vh` and `neat_weights.vh`, when your design uses them: constants that become part of the circuit,
  such as sizes, or weights that are the same for every session. The circuit is placed and routed once, so these
  files must be the same in the three folders. Only the image differs between the sessions;
- optionally `affine.json`, a copy of the read-out constants of the session for your own use. The score uses the
  constants in `submission.json`.

`evaluate/subm.py --check` tells you when a file breaks one of the smaller rules, for example a symbolic link under
`rtl/` ([the list](../evaluate/README.md#what-the-check-of-the-verilog-refuses)).

**`pipeline/`** is run by us in two steps, with the commands of `submission.json`, from the folder of the
submission, offline: `train` for all sessions, then `generate` for each session. It must give the same result on
every run. A common trap: sums and means of float32 arrays in NumPy can depend on how the array lies in memory.
Compute statistics in float64.

### The fields of `submission.json`

| Field | Meaning |
|---|---|
| `team` | the name of your team, one line of at most 80 characters |
| `members` | optional: the names of the members, one line of at most 80 characters each. They are published with your entry. Leave the field out and send the names by e-mail if you prefer not to publish them |
| `contact` | optional: an address that you are happy to publish |
| `design` | a short name of the design for the tables, one line of at most 80 characters |
| `category` | optional: what is loadable in your design and where it is stored |
| `rtl` | the list of your Verilog files: `.v` or `.sv` files in `rtl/`, outside `rtl/gen/` |
| `clock_period_ns` | the clock period |
| `utilisation_pct` | how densely the cells are packed: the share of the core area that your cells fill after synthesis, a whole number from 5 to 80. The starter design uses 50 and the baseline 20. A lower value leaves more room for the wires. Without the field we use 20 ([more](../flow/README.md#utilisation)) |
| `macros` | optional: the SRAM22 blocks, `{"sram22_2048x32m8w8": ["u_mem0", "u_mem1"]}`, with the instance names of your Verilog ([`flow/macros/README.md`](../flow/macros/README.md)) |
| `pipeline` | the two commands: `train` with `{data_dir}` for the folder of the data, `generate` with `{session}` |
| `sessions` | for each session the read-out constants, `"affine": {"x": [a, b], "y": [a, b]}`; your pipeline writes them |
| `notes` | optional: anything else we should know, for example how long the pipeline takes |

A field that the check does not know is refused, with the name it probably meant.

## How to submit

1. Run the four commands of ["Before you submit"](../evaluate/README.md#before-you-submit). The first takes
   seconds: `evaluate/subm.py --check mysub`.
2. Make a new public git repository from the contents of your folder. `submission.json`, `rtl/`, `pipeline/`, the
   licence file and the description are at the top of this repository. Commit `rtl/gen/` as your pipeline wrote
   it. Before you push, write the names of your team and of your design into `submission.json`, replace its
   `notes`, and replace `README.md` by your own description. Do not send a fork of the challenge repository with
   your folder inside: we look for `submission.json` at the top.
   ```bash
   cd mysub
   git init -b main && git add . && git commit -m "our first submission"
   git remote add origin <the address of your new, empty, public repository>
   git push -u origin main
   git rev-parse HEAD     # the commit hash that you send us
   ```
3. Send the address of the repository and the commit hash to info@neat-symposium.org, with the names of the team
   members if `submission.json` does not list them.

We check the files of your repository and add your submission to the list on the
[leaderboard page](../LEADERBOARD.md). If something is missing, we tell you as soon as possible.
[FAQ.md](../FAQ.md#the-evaluation) says what happens then, and the rules are in [`RULES.md`](../RULES.md).
