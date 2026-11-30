# AI-Use Log

**Author:** Naman Jain  
**AI Tool Logged:** Claude Code (Opus 5.5)  
**Scope:** Five key exchanges from my workflow illustrating how I used AI for debugging, algorithm design, and analysis, alongside instances where I pushed back, corrected course, or verified its output.

## Summary of Selected Exchanges

1. **Protecting the Reference Package (`[DISAGREE]`):** I caught a destructive side effect in a routine command the AI suggested.
2. **Debugging & Re-Architecting QSVT:** I worked with the AI to isolate four bugs in my initial QSVT implementation and pivot to a shifted, parity-split Chebyshev formulation.
3. **Rejecting Shortcuts & Over-Engineering (`[DISAGREE]`):** I pushed back on an $O(N^3)$ eigendecomposition block encoding, decorator abstractions, and bloated CSV logging.
4. **Validating VITE & Expressivity Limits :** I fixed my variational ITE skeleton and verified that its $\sim 10^{-1}$ error comes from ansatz expressivity rather than implementation bugs.
5. **Debating the $1/p_{\mathrm{flag}}$ Shot-Noise Penalty (`[DISAGREE]`):** I worked through a scientific disagreement with the AI over how post-selection decay affects shot counts under absolute versus relative accuracy targets.
---

## 1. Protecting `candidate/` and Catching a Destructive Command

* **Date :** 2026-11-28 

**What I Asked:**  
I instructed the AI to re-read the project brief carefully, record all graded constraints, and follow a strict rule never to modify the `candidate/` package.

**What the AI Did:**  
It added a hard rule against modifying `candidate/` to `CLAUDE.md` and its persistent memory. When it re-checked its own earlier setup notes, it realized it had previously listed `python shell_reference.py` as a routine command—which silently overwrites `candidate/reference_values.csv`. It removed that command and confirmed via `git status` that `candidate/` was untouched.

**My Takeaway & Impact:**  
This was an early, necessary guardrail. The AI had recommended a CLI command without inspecting its file-write side effects, which would have violated a hard constraint of the brief. By making the "never touch `candidate/`" boundary explicit, I prevented accidental corruption of the ground-truth reference data for the rest of the project.

---

## 2. Diagnosing Four QSVT Bugs and Pivoting to Shifted Parity-Split QSVT

* **Date:** 2026-11-28/29

**What I Asked:**  
I asked the AI to audit my initial QSVT implementation in `method_qsvt.py` against `shell_reference.quantities`. After I manually fixed two of the issues it found, I asked it to verify my changes and implement remedies for the remaining two.

**What the AI Did:**  
My initial implementation had severe errors (heat fraction up to $1.07$ against a reference of $0.25$, and norm retention $0.58$ against $0.21$). The AI isolated four separate bugs:

1. Complex block output ($P + iQ$)
2. Silent rescaling in `qp.BlockEncode`
3. Squared norm retention: 
4. Kinked target function & monomial blow-up: Approximating $e^{-\tilde{s}|x|}$ suffered from a non-analytic kink at $x = 0$ (slow $O(1/d)$ convergence) and monomial coefficient blow-up past degree $32$. 

**My Verification & Impact:**  
This was the decisive technical turning point of the project. After applying all four fixes, my QSVT implementation matched `expm_multiply` across all $8$ reference cases to within $ 10^{-7}$ in $F(s)$ and $R(s)$, with angle-reproduction error $\le 3 \times 10^{-8}$. More importantly, the polynomial degree dropped from failing at degree $32$ to scaling cleanly as $O(\sqrt{\tilde{s}}) = O(\sqrt{N})$.

---

## 3. Rejecting the $O(N^3)$ Block-Encoding Shortcut and Over-Engineered Tooling

* **Date:** 2026-11-29

**What I Asked:**  
I pushed back on three design choices the AI had introduced during the modular refactor: (1) using an $O(N^3)$ `eigh`-based dense dilation for $U_Y$, (2) wrapping classically expensive functions in a custom `@classically_expensive` decorator and registry, and (3) logging bloated metadata (timestamps, stage timings, $\alpha$, $\tilde{s}$, $\kappa$, validation errors) into every CSV row. I told the AI to replace the decorator with plain comments and trim the CSV outputs so I could run clean ablations myself.

**What the AI Did:**  
It removed the decorator, registry, and `--cost-report` CLI flags, replacing them with comments documenting asymptotic cost, rationale, and fault-tolerant replacements. It trimmed each CSV row to minimal key and observable columns, moved validation checks out of the default sweep path, and left `block_encoding_unitary` isolated for me to revisit.

**My Takeaway & Impact:**  
This disagreement kept both my codebase and my scientific narrative honest. The AI's instinct was to add framework-style abstractions (decorators/registries) and verbose logging, whereas my benchmark needed minimal, transparent CSVs and explicit caveats about simulation shortcuts. Flagging the $O(N^3)$ dense dilation as a non-scalable shortcut also directly shaped the *Implementation* caveat in my final report (and motivated my later exploration of a sparse gradient block encoding in Entry 13).

---

## 4. Validating VITE and Isolating Ansatz Expressivity vs. Code Bugs

* **Date:** 2026-11-29 

**What I Asked:**  
I asked the AI to audit my initial Variational Imaginary Time Evolution skeleton (`method_varITE.py`), list the bugs, and then build a clean, runnable implementation (`vite_heat.py` and `run_vite.py`) matching my QSVT script structure.

**What the AI Did:**  
It confirmed that McLachlan VarQITE ($A\dot{\bm{\theta}} = -\bm{C}$) with classical norm tracking was a valid second algorithm class, while catching several bugs in my skeleton (both Hadamard-test branches applying the ansatz, wrong measurement wire, `qp.grad` on a tuple QNode, metric tensor on the wrong circuit, missing step scaling $s/\text{steps}$, random initialization instead of $\psi(0)$, and missing norm tracking via $d\ln\|\psi\|/d\tau = -\langle S \rangle$). It implemented `vite_heat.py` using real-valued `RY` + `PauliRot("YZ")` layers initialized at $\bm{\theta} = \bm{0}$, exact metric tensor with `lstsq`, and RK4 integration.

**My Verification & Impact:**  
To make sure VITE's poor accuracy was not a bug in my implementation, I had the output cross-checked against an independent NumPy McLachlan solver (using finite-difference Jacobians and $A = J^\top J$). Both agreed to $\sim 10^{-6}$ on $8 \times 16$ ($\beta = 0.2, s = 0.1$, 1 layer: $F = 0.83070$ vs. reference $0.91414$; $R = 0.75335$ vs. $0.76651$), proving the error came from ansatz expressivity rather than a bug. When I tested $2$ layers ($26$ parameters), accuracy actually got *worse* ($F = 0.818, R = 0.733$) at over $5\times$ the runtime ($16\text{ s/step}$ vs. $3\text{ s/step}$)—giving me a quantitative basis for rejecting VITE in favor of QSVT.

---

## 5. Debating the $1/p_{\mathrm{flag}}$ Shot-Noise Penalty: Absolute vs. Relative Targets

* **Date:** 2026-11-29 

**What I Asked:**  
I requested a two-panel scaling figure whose second panel would plot QSVT shot counts against $s$ to show "the $1/p_{\mathrm{flag}} \propto 1/R(s)^2$ penalty at $s = 1$," and I asked to standardize naming from `VarQITE` to `VITE`.

**What the AI Did:**  
The AI pushed back on my premise using an analytical derivation and my own CSV data: under my stated **absolute** error target ($\varepsilon = 10^{-2}$), the shot count for $R(s)$ is

$$
N_s \approx \frac{R(s)^2(1 - p_{\mathrm{flag}})}{4\, p_{\mathrm{flag}}\, \varepsilon^2}.
$$

Because $p_{\mathrm{flag}} = (\kappa R(s)/2)^2$, the $R(s)^2$ factors cancel, leaving $N_s \approx 1/(\kappa^2 \varepsilon^2)$. Empirically on $32 \times 64$, total shots for $\varepsilon = 10^{-2}$ grew only $1.3\times$ from $s = 0.1$ to $s = 1.0$ ($6.1\text{k} \to 7.7\text{k}$), even though $p_{\mathrm{flag}}$ dropped $6.6\times$ ($0.295 \to 0.045$). The $1/p_{\mathrm{flag}}$ blow-up only appears under a **relative** accuracy target (where shots jump $15.9\times$).

**My Takeaway & Impact:**  
This was a valuable reverse disagreement where the AI caught a subtle error-propagation misconception before it made it into my report. Instead of misstating that absolute-error shot counts scale as $1/R(s)^2$, I framed my final main-text figure (Fig. 3b) accurately around the ancilla post-selection probability $p_{\mathrm{flag}}$ itself ($4.5\%$ at $s = 1.0$, i.e., $1$ success per $22$ shots), while correctly attributing the $s$-dependence of total work under an absolute target to the growing polynomial degree ($d_e + d_o$: $35 \to 103$).
