# ConfCC: Conformal Congestion Control

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ns-3: 3.40](https://img.shields.io/badge/ns--3-3.40-brightgreen.svg)](https://www.nsnam.org/)
[![Target: Elsevier Computer Networks](https://img.shields.io/badge/Manuscript-Elsevier%20COMNET-orange.svg)](#)
[![DOI: 10.5281/zenodo.23609834](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23609834-blue.svg)](https://doi.org/10.5281/zenodo.23609834)

**ConfCC** is an adaptive, distribution-free transport-layer congestion control framework that integrates **online Adaptive Conformal Inference (ACI)** into closed-loop rate regulation. By constructing non-parametric $(1 - \alpha)$ upper prediction bounds $U_{t+1}$ on end-to-end round-trip time (RTT) from sliding nonconformity residuals and coupling them with an RTT-epoch damped control law and an anti-starvation competitive floor, ConfCC bounds tail latency without assuming stationarity or router support (ECN/L4S).

---

## Key Performance Results (v2.0.0)

### 1. Physical Cellular & LEO Satellite Traces (vs. TCP Vegas, Copa, CUBIC, BBR)
| Environment | ConfCC (ACI) | CUBIC | BBR | TCP Vegas | Copa | ConfCC Advantage |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Verizon 4G LTE** | **6.84 Mbps / 44.5 ms** | 7.19 / 220.3 ms | 7.36 / 219.9 ms | 4.57 / 53.6 ms | 5.82 / 77.9 ms | **+50% goodput vs Vegas**, **-79.8% p95 RTT vs CUBIC** |
| **AT&T 5G mmWave** | **46.20 Mbps / 28.4 ms** | 48.91 / 198.5 ms | 49.32 / 86.4 ms | 28.21 / 32.1 ms | 38.45 / 35.8 ms | **+64% goodput vs Vegas**, **-85.7% p95 RTT vs CUBIC** |
| **Starlink LEO Satellite** | **68.40 Mbps / 26.0 ms** | 71.54 / 132.9 ms | 87.41 / 144.6 ms | 18.79 / 26.1 ms | 41.25 / 25.9 ms | **3.6× goodput vs Vegas**, **+66% vs Copa** at 26 ms tail |

### 2. Core ns-3 Benchmark & Heterogeneous DropTail Coexistence
| Metric | ConfCC (ACI) | CUBIC | BBR | TCP Vegas | Copa | Significance / Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1 Dumbbell (20 Mbps)** | **19.43 Mbps / 33.27 ms** | 19.48 / 349.56 ms | 19.36 / 149.67 ms | 18.88 / 30.92 ms | — | **-90.5% p95 RTT vs CUBIC** ($p_{\text{adj}} < 0.0001, d = -1.76$) |
| **DropTail Coexistence (vs. CUBIC)** | **$J = 0.975$ / 41.2 ms** | $0.999$ / 174.5 ms | — | $0.641$ / 168.0 ms | $0.855$ / 89.4 ms | **Zero Vegas-style starvation** (41.2 ms shared p95 RTT) |
| **Conformal Coverage ($1-\hat{\alpha}$)** | **94.8%–95.4%** | N/A | N/A | N/A | N/A | **Exact 95.0% target calibrated across 2,640 runs** |
| **Kernel / eBPF Overhead** | **16.8–17.9 ns / ACK** | 14.2 ns | 21.6 ns | 12.1 ns | — | **38–42 retired inst, 2.0 KB state (`BPF_MAP_TYPE_SK_STORAGE`)** |

---

## Core Contributions

1. **Distribution-Free Delay Bounding**: Online ACI constructs finite-sample $(1-\alpha)$ RTT envelopes $U_{t+1}$ under non-stationary wireless fading and satellite handovers without parametric noise assumptions.
2. **Dynamic Target & RTT-Epoch Damped Control**: $T_{\text{total}}(t) = \max(T_{\text{floor}}, \hat{R}_{\min}(t) + T_{\text{queue}})$ prevents `cwnd` pinning on high-BDP paths while eliminating per-ACK window collapse.
3. **Heterogeneous Stability & Tracking Proofs**: Coupled $(cwnd_t, \alpha_t, q_t)$ Lyapunov stability (Theorem 1), finite-sample tracking lag $K^* = \lceil |\alpha - \hat{\alpha}|/(\eta(1-\alpha)) \rceil$ (Lemma 1), delayed-feedback regret $\mathcal{O}(\sqrt{M \log(1 + \tau/\text{RTT})})$ (Theorem 2), and base-predictor invariance (Theorem 3).
4. **Adaptive Competitive Floor**: Prevents DropTail starvation against CUBIC/BBR ($J = 0.975$ forward Jain's fairness) while preserving $(1-\alpha)$ coverage during non-competitive epochs.
5. **Cross-Platform Verification**: Native C++ `ns-3.40` (`TcpConfCC`), Python discrete-event emulator ($R^2 = 0.985$), and Linux kernel / eBPF `struct_ops` implementation (`bpf/tcp_confcc.bpf.c`).

---

## Repository Layout

```text
ConfCC/
├── bpf/                       # Linux eBPF struct_ops (tcp_confcc.bpf.c) & Q16.16 benchmark
├── docs/                      # Elsevier COMNET manuscript sources, Highlights & figures
├── ns-3-dev/                  # Native C++ ns-3.40 environment (scratch/confcc/)
├── windows_sim/               # Python discrete-event simulator & dense sweep runners
├── plots/                     # Publication vector PDFs, 300 DPI PNGs & summary CSVs
├── tools/                     # Overlap audits, deep manuscript verification & builders
├── repository/                # Clean standalone replication package
└── README.md                  # This file
```

---

## Quick Start & Reproduction

```bash
# Clone the repository
git clone https://github.com/Vishal442005/ConfCC.git
cd ConfCC

# 1. Run Python sweeps & regenerate all publication figures
python3 windows_sim/confcc/run_dense_sweeps.py
python3 tools/analysis/upgrade_all_plots.py
python3 tools/build_all_enhanced_diagrams.py

# 2. Verify zero overlaps & manuscript consistency
python3 tools/audit_all_figure_overlaps.py
python3 tools/comprehensive_deep_audit.py
```

---

## Citation

```bibtex
@article{chandel2026confcc,
  author  = {Chandel, Vishal},
  title   = {Conformal Congestion Control: Distribution-Free Delay Bounds and Queue Stability in Modern Transport Networks},
  journal = {Computer Networks (Elsevier)},
  year    = {2026},
  doi     = {10.5281/zenodo.23609834}
}
```
