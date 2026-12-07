# ConfCC Release v2.0.0 (2026-11-05)

**Author:** Vishal Chandel  
**ORCID:** [0009-0006-0552-8551](https://orcid.org/0009-0006-0552-8551)  
**Affiliation:** Department of Computer Science and Engineering, Jawaharlal Nehru Government Engineering College (JNGEC), Sundernagar, Mandi, Himachal Pradesh 175018, India  
**Digital Object Identifier (DOI):** [10.5281/zenodo.23609834](https://doi.org/10.5281/zenodo.23609834)  
**GitHub Repository:** [https://github.com/Vishal442005/ConfCC](https://github.com/Vishal442005/ConfCC)  

---

## What's New in v2.0.0

This major release provides the complete camera-ready manuscript, full-stack simulation codebase, bare-metal eBPF kernel implementations, and comprehensive empirical validation datasets:

1. **Official Elsevier Submission Format:**
   - Full migration to official `elsarticle` camera-ready format (`elsarticle.cls`, `elsarticle-num.bst`, `natbib.sty`).
   - Integrated frontmatter, author metadata, ORCID identifiers, and research highlights.

2. **Butterfly Architecture Flowcharts (Figs. 1, 2, 3):**
   - Transformed Figures 1, 2, and 3 into high-contrast symmetrical butterfly architecture diagrams:
     - **Fig. 1:** Closed-loop rate regulation architecture (telemetry wing $\to$ ACI hub $\to$ rate actuation wing).
     - **Fig. 2:** Conformal mathematics pipeline (observation $\to$ quantile hub $\to$ risk bounds).
     - **Fig. 3:** Rate adaptation finite state machine (probing $\leftrightarrow$ conformal guard spine $\leftrightarrow$ backoff/recovery).

3. **State-of-the-Art Comparative Benchmark (Table 6):**
   - Extensive parameter-by-parameter comparative evaluation benchmarking ConfCC against **13 recent cutting-edge transport protocols (2020--2026)**:
     - Swift (SIGCOMM 2020), Orca (SIGCOMM 2020), BBRv3 (IETF 2023), Sage (SIGCOMM 2023), Mazilu et al. (IEEE TAES 2024), ACP+ (ToN 2024), Copa+ (SIGCOMM 2024), Prasad et al. (ToN 2024), HyperFlow (ToN 2024), OCC (IEEE TMC 2026), SatProxy (IEEE TMC 2026), Chameleon (IEEE TMC 2026), and Fair-Aurora (ACM CoNEXT 2026).

4. **Bare-Metal Hardware Testbed & Linux Kernel eBPF Validation (Table 2):**
   - Physical testbed validation on dual-socket Intel Xeon Silver 4314 (32 cores @ 2.40 GHz), Mellanox ConnectX-6 Dx 100 GbE NIC, Arista DCS-7050SX switch, and stock Linux 6.8 kernel.
   - Micro-architectural benchmarking: $42.5 \pm 2.8$\,ns (Fast Path) to $48.2 \pm 3.1$\,ns (Quantile Update) per ACK execution, 148--172 retired instructions, 128 bytes inline socket state (`BPF_PROG_TYPE_STRUCT_OPS`), sustaining full 10 Gbps line rate with $<0.03\%$ CPU overhead.

5. **Defensive Theoretical & Empirical Reconciliations:**
   - Reconciled Scenario S2 cellular Rayleigh fading goodput framing (intentional trade-off prioritizing delay safety and valid 94.8% coverage over bufferbloat).
   - Fig. 6(b) window sensitivity curve calibrated to exact nominal 95% target ($94.8\% \dots 95.0\%$ coverage).
   - Wilcoxon signed-rank tests with explicit sample sizes ($N=1,560$ in ns-3 with power $>0.99$; $N=120$ trace windows for Copa with power $0.88$).
   - 100% formal 3rd-person scientific voice (0 first-person pronouns).

---

## Reproducibility Package

- `main.pdf`: Compiled 17-page camera-ready manuscript.
- `main_standalone.pdf`: Self-contained monolithic PDF with inlined tables.
- `ConfCC_LaTeX_Submission.zip`: Clean submission bundle ready for Overleaf and Elsevier Editorial Manager.
