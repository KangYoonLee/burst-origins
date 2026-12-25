# Burst Origins

When ranks enter an All-to-All at different times, which peers start communicating first? Does traffic concentrate around the last arrival? This project compares Transformer-MoE execution traces with NIC byte counters and host TCP captures on four CPU hosts using PyTorch Gloo.

## Start here

| Goal | Where to start | What you get |
| --- | --- | --- |
| Inspect the November 21 results | Open `START_HERE.html` in the private v2 handoff | Figures and a research summary on one computer |
| Recompute those results | Run `replay.py` inside the private bundle | Timing tables and two reconstructed case figures |
| Collect **new PCAPs** | Follow [four-host packet capture](#collect-new-pcaps) | One `packets.pcap` per host, traces, NIC counters and clock samples |
| Run training with NIC counters only | Follow [experiment setup](docs/EXPERIMENT_SETUP.md) | `moe-exp/run_measured_moe.sh` runs training and probes without launching tcpdump |

The public checkout contains the training and capture code. The private v2 bundle adds offline analysis code and reduced data. To inspect the original packet headers, obtain the original node archives through an authorized private transfer. A fresh run produces different packets and timestamps.

## Replay the November 21 data locally

Extract the outer handoff ZIP. Open the `BurstOrigins` folder and leave the inner archives compressed. Read `RUN_GUIDE.html` or the included PDF for Windows and other setup instructions. No CloudLab allocation, GPU, PyTorch or DeepSpeed installation is needed for replay.

On Linux with Python 3.12, run these commands **inside the extracted bundle**.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python replay.py --check
.venv/bin/python replay.py --output results_local
```

Look for `READY`, then `PASS`. Compare `results_local/frequency.csv` with the supplied `results/frequency.csv`. The checks cover 600 timing rows and two selected peer-traffic cases. The bundle stores positive TCP payload lengths, endpoint ranks and timestamps in `tcp_lengths.csv`. It omits packet bytes and TCP sequence numbers. The replay targets the bundled runs and reference tables. Adapting the analysis to new runs requires updating the input mapping and checks.

## Collect new PCAPs

Read the [CloudLab capture guide](scripts/cloudlab/README.md) first. Use four dedicated Linux hosts with one rank each, an isolated experiment network and permission to run tcpdump. The D5K2 capture wrapper sets five MoE layers and top-2 routing with four experts. When using the NIC-only script directly, export `MOE_LAYERS=5` and `MOE_TOP_K=2` on every host. Otherwise the training defaults are two layers and top-1. Use the same fresh run name on all hosts.

### 1. Check the network and install on each host

Use a fresh Git clone on each node. The capture wrapper reads the commit with `git rev-parse HEAD`. A ZIP export lacks the Git metadata.

```bash
git clone https://github.com/KangYoonLee/burst-origins.git "$HOME/burst-origins"
cd "$HOME/burst-origins"
git rev-parse HEAD
ip -br -4 addr
```

Confirm matching commits on all four hosts. The bootstrap assumes an apt-based Linux image with Git and Python 3 available. The original setup used data NIC `enp65s0f0np0`, subnet `10.10.1.0/24`, ranks 0–3 at `10.10.1.1` through `10.10.1.4`, control NIC `eno33np0` and probe CPUs 6 and 7. If the network differs, review the bootstrap subnet check, smoke-test rendezvous, control NIC and tcpdump filter in [scripts/cloudlab](scripts/cloudlab/). Changing `NIC_IFACE` alone leaves hard-coded addresses and filters unchanged.

In the same shell on each host, set a distinct rank and run the bootstrap. It installs system packages and builds a disposable environment at `~/moe-env` with CPU PyTorch 2.6.0 and DeepSpeed 0.19.7.

```bash
read -rp "Rank on this host (0-3): " RANK
export RUN=d5k2_capture_r01
export NIC_IFACE=enp65s0f0np0
bash scripts/cloudlab/bootstrap_moe_fresh.sh
test -x moe-exp/counter_probe_paced && echo "Probe ready"
```

Launch the smoke test concurrently on all four hosts. Wait for success on all four before proceeding.

```bash
bash scripts/cloudlab/experiment_control.sh smoke "$RANK"
```

Review the installer before running it on each host. It backs up and replaces DeepSpeed source files in the experiment environment.

```bash
bash install_instrumentation.sh --apply
bash scripts/capture_environment.sh
sudo -v
```

### 2. Calibrate and capture

Start one clock server on **each of nodes 1–3**. Confirm each log shows a listening server. Leave the servers running through the post-run calibration.

```bash
nohup bash scripts/cloudlab/experiment_control.sh server > ~/clock_sync_server.log 2>&1 < /dev/null &
CLOCK_PID=$!
sleep 1
cat ~/clock_sync_server.log
```

On **node 0 only**, enter the current control NIC IPv4 addresses for nodes 1–3. Keep this shell open for the post-run step.

```bash
read -r -p "Node 1 control IP: " CLOCK_PEER_1_IP
read -r -p "Node 2 control IP: " CLOCK_PEER_2_IP
read -r -p "Node 3 control IP: " CLOCK_PEER_3_IP
export CLOCK_PEER_1_IP CLOCK_PEER_2_IP CLOCK_PEER_3_IP
bash scripts/cloudlab/experiment_control.sh pre "$RUN"
```

After pre-calibration succeeds, launch this command **on all four hosts concurrently** from the repository root. It starts tcpdump in the background, runs two warmups and 20 measured iterations with NIC sampling, then stops capture and archives the node directory.

```bash
bash scripts/cloudlab/capture_moe_node.sh "$RANK" "$RUN" 2 20
```

After all ranks finish, run on **node 0 only**.

```bash
bash scripts/cloudlab/experiment_control.sh post "$RUN"
tar -czf "${HOME}/${RUN}_clock_sync.tar.gz" -C moe-exp/clock_sync "$RUN"
```

After the final calibration, stop each clock server in its original shell on nodes 1–3. Check that `ps -p "$CLOCK_PID" -o args=` still shows your clock server before running `kill "$CLOCK_PID"`.

### 3. Verify and save

Each node writes to `moe-exp/runs/<run>/node<rank>/`. Check the training return code, probe coverage and sample gaps. **The basic validation does not inspect the PCAP.** Check the packet count, kernel drops and actual data traffic separately on each host.

```bash
dir="moe-exp/runs/$RUN/node$RANK"
tail -n 8 "$dir/tcpdump.log"
tcpdump -nn -r "$dir/packets.pcap" -c 5 'tcp and greater 1000'
tar -tzf "${HOME}/${RUN}_node${RANK}.tar.gz"
```

The packet sample is a spot check. Verify coverage of the measured interval before interpreting timing. Save all four node archives, the separate node 0 clock archive and the per-host environment snapshots to private storage. Confirm the clock archive contains six CSVs, one pre/post pair for each peer. See [data storage](docs/DATA_STORAGE.md).

| Measurement | Files | Interpretation |
| --- | --- | --- |
| Application and DeepSpeed | `events_rankN.csv`, `moe_semantic_trace_rankN.csv` | Iteration and phase boundaries |
| NIC | `tx.csv`, `rx.csv` | Interface byte counters with a 100 µs target sampling period |
| TCP | `packets.pcap`, `tcpdump.log` | Host records with a 192-byte capture limit per record. These can contain payload fragments. |
| Local clocks | `local_clock_pre.csv`, `local_clock_post.csv` | Map PCAP wall time to local monotonic raw time |
| Cross-host clocks | `moe-exp/clock_sync/<run>/nodeN_{pre,post}.csv` on node 0 | Estimate offsets and drift relative to node 0 |

Keep raw files private. Timing alignment is approximate. NIC offloads can alter the size and timing of host records. A packet in a collective window can also belong to other communication. A fresh four-host run of this checkout has not been verified as part of the handoff.

## Reading the results

Entry skew is the difference between the latest and earliest rank entry times for one collective. Exit skew uses the same calculation at completion. **Pattern A** means entry skew ≥ 1 ms and exit skew ≤ 0.5 ms.

| Dataset | Forward All-to-All calls | Pattern A |
| --- | ---: | --- |
| November 6, 2026 · five baseline runs | 1,000 | 429 across both call types |
| November 21, 2026 · three packet-capture runs (r02–r04) | 600 | 88/300 Dispatch and 13/300 Return |

Each run has 20 measured iterations × 5 layers × 2 forward calls. Calls within a run share execution conditions. The two datasets have different runs and instrumentation. In selected cases, early ranks exchanged data before the last rank entered. Whether delaying a rank causes more concentrated traffic or longer iterations remains open.

In the five-run baseline, both consecutive calls met the Pattern A thresholds in 40/500 Dispatch → Return pairs and 20/400 Return → next-layer Dispatch pairs. This measures how often the pattern recurred. It leaves open whether a delay propagated between calls.

The November 21 archives recorded [1b91963d](https://github.com/KangYoonLee/burst-origins/commit/1b91963d6850bdf78de341f9098bdb1a6b906d35). The [November 21 source snapshot](https://github.com/KangYoonLee/burst-origins/commit/ab58d183c3dd3ddf5de7df22e8d0dc703a1fcaee) includes the CloudLab scripts added to Git afterward. The historical commit alone cannot reconstruct the external launch scripts.

## Code and research notes

- [Training workload](moe-exp/actual_moe_train.py) and [DeepSpeed instrumentation](DeepSpeed-Instrumentation/)
- [NIC probe](moe-exp/counter_probe_paced.c) and [coverage checks](moe-exp/verify_capture.py)
- [Measurement protocol](docs/MEASUREMENT_PROTOCOL.md) and [research roadmap](docs/RESEARCH_ROADMAP.md)

## Attribution

The instrumented sources retain Microsoft DeepSpeed 0.19.7 and adapted FairScale notices. See [third-party notices](third_party/README.md) for applicable terms. This repository does not assign a blanket license to unrelated source material.
