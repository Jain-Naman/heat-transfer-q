# AI-Use Log

**Author:** Naman Jain  
**Tool:** Claude Code (Opus 5.5)

---

### 1. Protecting `candidate/` `[DISAGREE]` (2026-11-28)
In its initial setup notes, the AI listed `python shell_reference.py` as a routine command without noticing that it overwrites `candidate/reference_values.csv`. I told it to re-read the brief and add a hard rule never to modify `candidate/`. It removed the command, and I verified with `git status` that `candidate/` was untouched.

### 2. Debugging QSVT (2026-11-28/29)
My first QSVT script (`method_qsvt.py`) was far off ($F = 1.07$ vs. $0.25$). The AI helped isolate four bugs: raw QSVT outputs $P + iQ$ (missing real-part extraction), `qp.BlockEncode` silently rescaling the matrix, missing the square root on norm retention, and fitting the kinked $e^{-\tilde{s}|x|}$ in the monomial basis. I fixed the rescaling and norm retention myself, and had the AI implement the real-part ancilla and the shifted parity-split Chebyshev fit on $Y = 2\tilde{S} - I$. Verified against `expm_multiply`: all $8$ reference cases now match to $\le 10^{-7}$, with degree scaling as $O(\sqrt{N})$.

### 3. Rejecting the $O(N^3)$ dilation and over-engineering `[DISAGREE]` (2026-11-29)
During a refactor, the AI used an $O(N^3)$ `eigh` dilation for $U_Y$, wrapped classically expensive functions in a custom `@classically_expensive` decorator and registry, and dumped excessive metadata into every CSV row. I pushed back and had it replace the decorator with plain comments, trim the CSVs to minimal columns for my own ablations, and leave `block_encoding_unitary` isolated as an explicit simulation shortcut.

### 4. Validating VITE (2026-11-29)
I asked the AI to audit my broken `method_varITE.py` skeleton (wrong measurement wire, both Hadamard-test branches applying the ansatz, missing norm tracking via $d\ln\|\psi\|/d\tau = -\langle S \rangle$, etc.) and rewrite it as `vite_heat.py`. To confirm the large errors were not another bug, we cross-checked against an independent NumPy McLachlan solver; both agreed to $\sim 10^{-6}$ ($F = 0.8307$ vs. exact $0.9141$ on $8 \times 16$). Testing $2$ layers made both accuracy and runtime worse, confirming the bottleneck is ansatz expressivity.

### 5. Shot-noise scaling under absolute vs. relative targets `[DISAGREE]` (2026-11-29)
I asked for a plot showing the $1/p_{\mathrm{flag}} \propto 1/R(s)^2$ shot-count penalty at $s = 1$. The AI pushed back with the derivation: for an absolute target $\varepsilon = 10^{-2}$,
$$
N_s \approx \frac{R(s)^2(1 - p_{\mathrm{flag}})}{4\, p_{\mathrm{flag}}\, \varepsilon^2},
$$
and because $p_{\mathrm{flag}} = (\kappa R(s)/2)^2$, the $R(s)^2$ factors cancel ($N_s$ only grew $1.3\times$ on $32 \times 64$ despite $p_{\mathrm{flag}}$ dropping $6.6\times$). The $1/p_{\mathrm{flag}}$ blow-up only applies to a relative error target. I verified the math, updated Fig. 3b to plot $p_{\mathrm{flag}}$ directly ($4.5\%$ at $s = 1$), and corrected the write-up.