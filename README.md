<h1 align="center">
  <img src="docs/assets/dyq.svg" alt="DyQ-VLA" width="288">
</h1>

<p align="center">
  <strong>DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness</strong>
</p>

<p align="center">
  <a href="https://zhengzihaopku.github.io/">Zihao&nbsp;Zheng</a><sup>1,*</sup> &nbsp;
  <a href="https://github.com/i6bimua">Hangyu&nbsp;Cao</a><sup>1,*</sup> &nbsp;
  <a href="https://cybertime-cs.github.io/">Chibang&nbsp;Tao</a><sup>2</sup> &nbsp;
  <a href="https://lusunn111.github.io/">Zhihao&nbsp;Mao</a><sup>1</sup> &nbsp;
  Lingyue&nbsp;Zhang<sup>1</sup> &nbsp; Maoliang&nbsp;Li<sup>1</sup><br>
  Jiayu&nbsp;Chen<sup>1</sup> &nbsp; Hailong&nbsp;Zou<sup>1</sup> &nbsp; Xuanzhe&nbsp;Liu<sup>1</sup> &nbsp;
  Donggang&nbsp;Cao<sup>1</sup> &nbsp; Hong&nbsp;Mei<sup>1</sup> &nbsp; Xiang&nbsp;Chen<sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup>&nbsp;Peking&nbsp;University &nbsp; <sup>2</sup>&nbsp;Northwestern&nbsp;Polytechnical&nbsp;University<br>
  <sub>* Equal contribution · † Corresponding author</sub>
</p>

<p align="center">
  <a href="https://iclr.cc/Conferences/2027"><strong>ICLR&nbsp;2027</strong></a> ·
  <a href="https://arxiv.org/abs/2603.07904"><strong>Paper</strong></a> ·
  <a href="https://zhengzihaopku.github.io/DyQ-VLA/"><strong>Project&nbsp;Page</strong></a> ·
  <a href="#quick-start"><strong>Quick&nbsp;start</strong></a> ·
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
<a href="#results">
<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/highlights-mobile.svg">
  <img width="100%" src="docs/assets/highlights.svg" alt="π₀.₅ on LIBERO achieves 1.93× rollout inference speedup over BF16, 97.8% success and 19.8% fewer steps than QuantVLA W4A8. On a physical robot, end-to-end speedup is 1.59× over BF16.">
</picture>
</a>
</p>

**DyQ-VLA** speeds up each π₀.₅ forward pass and reduces the number of steps needed to finish a task.

For vision-language-action (VLA) models in closed-loop robot manipulation, **inference efficiency** depends on both per-step latency and the number of execution steps. DyQ-VLA studies how quantization changes action errors and how those errors affect task completion.

![An action error changes the next observation. The joint distribution separates into translation errors with a stable center and rotation errors whose center shifts over time.](docs/assets/action-error-correlation.png)

Quantization widens the spread of **translation errors** around a relatively stable center. **Rotation errors** stay more concentrated, but their center drifts as the robot moves.

Each action changes the next observation. [Figure 2](https://arxiv.org/pdf/2603.07904v4#page=3) shows that rotation drift also occurs in full precision. [Figure 3](https://arxiv.org/pdf/2603.07904v4#page=5) isolates how quantization increases the variance of translation errors.

## How DyQ-VLA works

DyQ-VLA uses [execution feedback](dyq_method/controller.py) to select activation precision for each query. It tracks [rotation residuals](dyq_method/rotation_debt.py) across steps and compensates for accumulated drift. Both precision plans share the same 4-bit weights.

![DyQ-VLA combines dynamic activation quantization with residual-based rotation compensation.](docs/assets/framework.png)

The [dynamic precision controller](dyq_method/controller.py) uses translation deficit and angular acceleration. The [rotation compensator](dyq_method/rotation_debt.py) tracks signed quantization residuals. [Figure 4](https://arxiv.org/pdf/2603.07904v4#page=6) shows how the two work together.

## Results

**LIBERO** · Success rates cover all four suites. Steps are averaged over successful episodes. Speedup compares total inference time per rollout with BF16 on an NVIDIA A100.

| Model | Success · BF16 | Success · DyQ-VLA | Steps · QuantVLA → DyQ-VLA | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| π₀.₅ | 97.0% | **97.8%** | 186.4 → **149.5** | **1.93×** |
| GR00T-N1.5 | 86.1% | **88.5%** | 267.2 → **219.8** | **1.88×** |

Compared with QuantVLA W4A8, DyQ-VLA reduced the mean steps to success by **19.8%** for π₀.₅ and **17.7%** for GR00T-N1.5. On RoboTwin 2.0, π₀.₅ took **18.9%** fewer steps. [Tables 1–2](https://arxiv.org/pdf/2603.07904v4#page=8)

**Agilex Piper-X** · Across six tasks, DyQ-VLA achieved a **1.59× end-to-end speedup** over BF16 with π₀.₅. The robot succeeded in 44 of 60 trials with DyQ-VLA and 45 with BF16.

![The Piper-X places fruit on plates, stacks cups, inserts a banana into a cup and closes a case after placing an orange inside.](docs/assets/real-world.png)

### Inference latency, execution steps and task efficiency

**Why can faster VLA inference still lead to longer trajectories?** A small action error can require extra corrective movements. On LIBERO with π₀.₅, QuantVLA W4A8 sped up each step by 1.32× over BF16, yet mean steps rose from 159.7 to 186.4. Its rollout inference speedup was 1.13×. DyQ-VLA took 149.5 steps and achieved 1.81× per step and 1.93× per rollout. [Tables 1–2](https://arxiv.org/pdf/2603.07904v4#page=8)

**Which timing metric includes robot motion?** Rollout inference time sums model inference across a task. The 1.59× end-to-end speedup measured on the physical robot includes execution time. [Table 3](https://arxiv.org/pdf/2603.07904v4#page=9)

**What does rotation compensation add?** With dynamic activation precision on π₀.₅, enabling compensation reduced mean rotation error from 14.47° to 13.23° and mean steps from 155.1 to 149.5. LIBERO success rose from 97.2% to 97.8%. [Ablation, Table 5](https://arxiv.org/pdf/2603.07904v4#page=10)

## Quick start

The release targets **π₀.₅ on LIBERO**. We tested it on Linux with one NVIDIA A100 40 GB and CUDA 12.6.

The π₀.₅ (pi0.5) implementation uses an [OpenPI checkpoint](docs/QUANTIZATION_REPRODUCTION.md#environment-and-public-checkpoint), frozen DuQuant post-training quantization (PTQ) parameters and CUDA Graphs for mixed-precision inference.

1. [Set up the server and simulator](docs/FIRST_RUN.md), build the CUDA extension and download the public checkpoint and tokenizer.
2. [Convert the checkpoint and rebuild the W4 archive](docs/QUANTIZATION_REPRODUCTION.md) using the included calibration. Verify the archive hash, then [capture one BF16 observation](docs/QUANTIZATION_REPRODUCTION.md#generate-a-graph-capture-observation) for CUDA graph initialization. Stop the BF16 server once the HDF5 file is ready.
3. Run the single episode below or [evaluate all ten LIBERO-10 tasks at initial state 0](docs/TESTING.md#public-closed-loop-evaluation).

<details>
<summary><strong>Run one LIBERO-10 episode</strong></summary>

This is the final command in the quantization guide. Run it only once, from the repository root in the policy-server terminal with the setup variables still defined.

```bash
"$SERVER_PY" runtime/run_dyq_vla.py \
  --client-python "$CLIENT_PY" \
  --checkpoint "$DYQ_ARTIFACTS/pi05_libero_pytorch" \
  --archive "$DYQ_ARTIFACTS/duquant_w4" \
  --capture-reference "$DYQ_ARTIFACTS/capture/data/references/torch_fp/libero_spatial/task_00/init_00_policyseed_0.h5" \
  --mode dynamic --suite libero_10 \
  --task-ids 0 --init-indices 0 \
  --output-root "$DYQ_ARTIFACTS/dyq_smoke"
```

Add `--dry-run` to inspect the commands without loading weights. Use a new output directory for each run. The launcher records `run_manifest.json` and `server.log` there.

</details>

<a name="public-modes-and-numerical-scope"></a>

<details>
<summary><strong>Compare dynamic and fixed precision</strong></summary>

Both precision plans share a single DuQuant W4 weight archive. The `--mode` flag controls activation precision and compensation.

| Mode | Activation plan | Rotation compensation |
| :--- | :--- | :--- |
| `dynamic` | The controller selects `low` or `high` per query | Enabled |
| `low` | **P4F4** · A4 for Prefix Gate/Up in layers 12–17, A8 for other packed Prefix modules | Disabled |
| `high` | **P8F4** · A8 for all packed Prefix modules | Disabled |

Both plans use W4A4 for the Flow MLPs in layers 2, 5, 8, 11, 14 and 17. The remaining Flow MLPs, vision and attention stay in BF16. Episode traces record Prefix and Flow bit widths separately.

The W4 recipe uses blocks of 32 and power-of-two scales. Use the [calibration files](config/quantization/pi05_libero_duquant/), [quantization scope](dyq_method/configs/libero_quantization_scope.json) and [controller profile](dyq_method/configs/libero_controller_profile.json) together to reproduce the released configuration.

</details>

<details>
<summary><strong>Check the included LIBERO-10 results</strong></summary>

The [paired evaluation](results/formal_libero10_500/formal_paired_analysis.json) covers 10 tasks with 50 initial states each. DyQ-VLA succeeded in 482/500 episodes and the OpenPI JAX reference in 464/500. These counts cover LIBERO-10 alone. The table above reports averages over four suites. See the [validation notes](docs/TESTING.md) for the full protocol.

</details>

## Citation

Zihao Zheng, Hangyu Cao, Chibang Tao, et al. (2026). [DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness](https://arxiv.org/abs/2603.07904). arXiv:2603.07904.

[Paper DOI](https://doi.org/10.48550/arXiv.2603.07904) · [CITATION.cff](CITATION.cff) · [Results and sources (JSON)](https://zhengzihaopku.github.io/DyQ-VLA/research.json)

[Export BibTeX from arXiv](https://arxiv.org/bibtex/2603.07904v4)

```bibtex
@misc{zheng2026dyqvladynamicquantizationcompensation,
      title={DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness},
      author={Zihao Zheng and Hangyu Cao and Chibang Tao and Zhihao Mao and Lingyue Zhang and Maoliang Li and Jiayu Chen and Hailong Zou and Xuanzhe Liu and Donggang Cao and Hong Mei and Xiang Chen},
      year={2026},
      eprint={2603.07904},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2603.07904},
}
```
