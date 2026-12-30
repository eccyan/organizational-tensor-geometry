# Tensor Geometry of Organizational Coordination: Incentive Misalignment, Higher-Order Complementarity, and the Cost of Synchronization

**Working paper v0.3** | December 30, 2026

**Daisuke Sato** · Independent Researcher

Working paper (not peer-reviewed). Manuscript licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); separately provided verification code under the MIT License.

**AI assistance disclosure:** The research question linking organizational evaluation gaps with tensor-based representations originated in a human–AI discussion. ChatGPT assisted in developing the mathematical formulation, deriving and checking illustrative propositions, reviewing related literature, drafting, and translation. The manuscript is a theoretical working paper; independent review of its claims and assumptions remains outstanding.

# Abstract

This paper proposes a finite mathematical framework for auditing organizational evaluation systems by separating three problems: misalignment between local incentives and organizational objectives, loss of information when joint outcomes are reduced to performance indicators, and the cost of synchronizing the information needed for collective decisions. We represent organizational value and the distribution of departmental actions as tensors. On the full binary state space, expected organizational value is identifiable from all marginal distributions of order at most k if and only if its Walsh expansion has degree at most k. When only selected indicators are available, sharp bounds on value follow from linear programming, and their worst-case width equals twice the best uniform approximation error of the value function by the observed indicators. An eight-state counterexample shows that sequential greedy metric selection can achieve an arbitrarily small fraction of the optimal worst-case width reduction, even with two equal-cost measurements. Feasible workflow constraints can eliminate the need for additional metrics: an ordered approval process may render an apparently higher-order outcome identifiable from a single existing rate. We then model the organization as a weighted communication graph and derive an information-theoretic lower bound for error-free synchronization under a fixed-length protocol. Finally, we show why aligning unilateral incentives need not select the globally efficient outcome and propose a design and empirical evaluation procedure for joint metrics and information-sharing interventions, including AI-assisted coordination. The results are theoretical, and the examples are synthetic. The contribution is a diagnostic framework integrating established tools, not a new theorem of arithmetic tensor geometry.

**Keywords:** organizational economics; performance measurement; complementarity; partial identification; tensor representations; communication costs; organizational design; AI agents.

# 1. Introduction

Firms decompose organizational objectives into departmental responsibilities, performance indicators, and incentives. Yet achieving the resulting local indicators does not necessarily create organizational value. Software development, security assurance, and operations may each meet reasonable targets while failing to deliver a usable release. The reason is that these activities may have to occur for the same case, version, and time window.

A natural response is to compare vectors of organizational objectives and performance weights. This identifies the direction in which an evaluation system rewards action. However, such a comparison may miss the dependence of organizational value on the combination of actions taken by several departments. The question is both informational and economic: which information vanishes when a joint process is projected onto local metrics, and what does it cost to coordinate the actions that the collective objective requires?

Arithmetic tensor geometry provides a motivating analogy: a placed tensor retains correlations across sites, and one studies the constraints on transforming and measuring such structures [9]. We do not use its number-theoretic product inequalities, its arithmetic preorders, or its divisibility arguments. Our “geometry” concerns the finite space of action profiles, its observable projections, and a weighted graph of permitted communication channels.

The paper addresses three research questions. (1) Under what conditions can expected organizational value be recovered from local or low-order performance indicators? (2) If it cannot be recovered, how large is the range of values compatible with the indicators, and which additional metrics would reduce that range? (3) Given a specified collective decision, what lower bound can be placed on the communication resources needed to coordinate it? These questions motivate distinct diagnostics for incentives, measurement, and coordination rather than a single score of organizational health.

# 2. Related literature and positioning

Holmström [1] examines moral hazard in teams, and Holmström and Milgrom [2] analyze the consequences of allocating incentives across multiple tasks. Baker [10] directly studies the discrepancy between the measure on which an incentive contract is based and the principal's objective. These contributions motivate our distinction between an observed KPI and an agent's marginal incentive. Milgrom and Roberts [3] analyze complementarities among organizational and technological choices, providing an economic foundation for considering joint rather than isolated actions.

Radner's team decision theory [4] and Garicano's model of knowledge organization [5] address distributed information and the costs of its acquisition and transmission. These studies motivate treating information availability separately from incentives. Network information theory [8] and function-computation cut-set bounds [11] provide established tools for reasoning about communication limits; our model has multiple departmental requirements and explicitly assumes a fixed communication schedule rather than claiming an extension of their capacity theorems.

Our statistical formulation builds on Fourier analysis on the Boolean cube [12], the study of higher-order dependence in information geometry [6], and partial identification [13]. In particular, Hailperin [14] is a direct predecessor of sharp linear-programming bounds for probabilities of logical events. The low-order identification result below is an elementary consequence of the Walsh basis; the linear programs and their duality are standard mathematical tools. The baseline-subtracted payoff in Section 7 is a weighted potential game [7] related to the difference rewards studied by Wolpert and Tumer [15].

Information selection and its complementarity have substantial precedents. Krause and Guestrin [16] show that information gain is not generally submodular and obtain guarantees under additional conditional-independence assumptions. Chen and Waggoner [17] study informational substitutes and complements in decision problems; Das and Kempe [18] quantify approximate submodularity and analyze greedy selection. Section 5.3 applies the complementarity issue to a different objective: reduction of worst-case partial-identification width given aggregate measurement functions, without assuming a specific prior distribution or expected decision utility. The counterexample does not establish the novelty of complementarity or greedy failure in general.

The intended contribution is therefore not the discovery of a new Fourier, probability-bound, or network-coding theorem. It is the integration of the foregoing tools into a workflow-level audit: distinguish incentive misalignment from measurement ambiguity and coordination cost, determine which case-level joins are worth instrumenting under process constraints, and use the resulting diagnosis to design interventions. A systematic review is still needed to establish whether an equivalent integrated framework already exists.

# 3. Organizational model

## 3.1 Actions, organizational value, and incentives

Consider n organizational units. Unit i has a finite action space A_i. For the principal results let A_i = {−1,+1}, where the two values may represent not ready and ready. An action profile a specifies the joint state of a single case. The external context s, such as task difficulty, regulation, or customer requirements, is held fixed or conditioned on in comparisons.

Let W(a;s) denote organizational value net of the resource cost of actions, but excluding communication costs, which are introduced separately in Section 6. Comparisons require common value units. Non-negotiable quality, safety, or legal requirements may instead be represented as constraints on feasible actions; they need not be monetized.

Let R_i(a;s) denote the effective payoff of unit i, including the benefits of its evaluation or compensation scheme and its relevant private effort costs. A recorded KPI is not the same as a payoff. Unless the response to measurement, rewards, and effort costs is known, the effective payoff function is an object of estimation rather than a direct transcription of an evaluation policy.

## 3.2 The incentive-gap vector

For fixed actions of the other units, define the unilateral difference operator

```math
\Delta_i f(a_{-i})=f(+1,a_{-i})-f(-1,a_{-i}).
```

**Definition 1 (Local incentive gap).** For pre-specified positive conversions α_i between payoff and value units, define

```math
g_i(a_{-i})=\alpha_i^{-1}\Delta_i R_i(a_{-i})-\Delta_i W(a_{-i}).
```

A zero gap means that marginal incentives coincide at the stated context. Opposite signs of the two differences indicate a direct conflict between the locally preferred action and the action that improves organizational value.

For a reference distribution μ over contexts, one may report a weighted root-mean-square gap

```math
G_{\mathrm{inc}}=\left(\sum_{i=1}^n w_i\,\mathbb{E}_{\mu}[g_i(A_{-i})^2]\right)^{1/2},
\qquad w_i\ge0,\quad\sum_i w_i=1.
```

The conversion factors and weights require sensitivity analysis. If payoff and value cannot credibly be expressed in comparable units, the rate of sign disagreement is a separate, more defensible measure. These measures concern the incentives created by an evaluation system, not individual moral character or capability.

## 3.3 Observation tensors and the outcome gap

Let P(a) denote the joint distribution of action profiles across cases. It is a nonnegative n-index tensor whose entries sum to one. The organizational value function W has the same dimensions. Their inner product yields expected value:

```math
\mathbb{E}_P[W]=\langle W,P\rangle=\sum_a W(a)P(a).
```

Each local attainment rate is a first-order marginal of P. The joint attainment of two units is a second-order marginal. Marginalization projects the complete action distribution onto a smaller set of indices. If an evaluation system retains only low-order indicators, it can discard dependencies relevant to W.

Given an agreed and feasible benchmark distribution P*, define the descriptive outcome gap by

```math
G_{\mathrm{out}}=\langle W,P^*-P\rangle.
```

A positive value favors the benchmark. Establishing its feasibility is a separate task. This gap is not, by itself, the causal effect of changing the evaluation system.

# 4. When are low-order indicators sufficient?

## 4.1 A counterexample: identical local KPIs, different organizational outcomes

Suppose 100 equal-value cases require both development completion and security approval before release. The two hypothetical organizations have the following joint states.

| Organization | Both complete | Development only | Security only | Neither |
|---|---:|---:|---:|---:|
| A | 50 | 0 | 0 | 50 |
| B | 0 | 50 | 50 | 0 |

Both report 50 completions and 50 approvals. Their local evaluation vectors are identical. Nevertheless, the organizational release rates are 0.5 and 0. If the marginal completion probabilities are p_1 and p_2, the joint completion rate q is constrained only by the sharp Fréchet bounds

```math
\max(0,p_1+p_2-1)\le q\le\min(p_1,p_2).
```

When both marginals are 0.5, the identified interval is [0,0.5]. The problem is not that the local indicators are inherently undesirable. They simply do not determine the value that depends on their conjunction.

## 4.2 A unique representation of higher-order value

On the binary cube, define the Walsh character χ_S(a)=∏_{i∈S} a_i for every subset S of the units, with χ_∅=1. Any real-valued W admits the unique expansion [12]

```math
\begin{aligned}
W(a)&=\sum_{S\subseteq[n]}\widehat W(S)\chi_S(a),\\
\widehat W(S)&=2^{-n}\sum_a W(a)\chi_S(a).
\end{aligned}
```

Terms of order one involve a single unit; terms of order two or higher represent components involving several units that cannot be represented by lower-order terms in this basis. Specifically, a second-order coefficient is one quarter of the uniform average over the remaining binary states of the corresponding mixed finite difference. It should not be equated with the conditional interaction at every fixed context; higher-order terms may change that conditional interaction's sign.

Write m_S(P)=E_P[χ_S(A)]. The outcome gap has the exact descriptive decomposition

```math
G_{\mathrm{out}}=\sum_{S\subseteq[n]}\widehat W(S)
\{m_S(P^*)-m_S(P)\}.
```

It separates first-order attainment, pairwise states, and higher-order components for a specified value function and basis. This is not causal attribution to individual departments.

## 4.3 Proposition 1: identification from low-order marginals

**Proposition 1.** Let 0 ≤ k ≤ n. Over all distributions on the full binary state space, agreement on all marginal distributions of order at most k implies equality of expected value for every pair of distributions if and only if

```math
\widehat W(S)=0\quad\text{for every }|S|>k.
```

**Proof.** Sufficiency follows because moments of order ≤ k are determined by their corresponding marginals. Taking expectations in the Walsh expansion then determines E[W].

For necessity, suppose |S_0|>k and ŵ(S_0)≠0. Consider

```math
P_\pm(a)=2^{-n}\left(1\pm\chi_{S_0}(a)\right).
```

Both are nonnegative distributions with mass one. Every set of at most k coordinates omits at least one coordinate of S_0; summation over that omitted coordinate cancels the signed term. Hence every marginal of order at most k agrees for P_+ and P_−. Yet

```math
\mathbb{E}_{P_+}[W]-\mathbb{E}_{P_-}[W]
=2^{1-n}\sum_a W(a)\chi_{S_0}(a)=2\widehat W(S_0)\ne0.
```

This is a contradiction. ∎

This proposition is a diagnostic about possible distributions, not a prediction about any particular firm. Feasible workflow constraints may allow much simpler identification, as shown in Section 5.4.

## 4.4 A three-unit example

Let a_1, a_2, a_3 represent the readiness of development, security, and operations. The release has unit value only if all three are ready:

```math
W(a)=\frac{(1+a_1)(1+a_2)(1+a_3)}{8}.
```

The distribution P_+ is uniform on the four states with a_1a_2a_3=+1; P_− is uniform on the remaining four states. They agree on every individual and pairwise marginal; in particular each unit is ready half of the time, any two units are jointly ready a quarter of the time, and all pairwise correlations are zero.

| Indicator | P+ | P− |
|---|---:|---:|
| Readiness of each unit | 50% | 50% |
| Joint readiness of any pair | 25% | 25% |
| Third-order moment | +1 | −1 |
| Expected release value | 0.25 | 0 |

The calculation is reproduced in Appendix A. Even complete knowledge of pairwise correlations does not determine a genuinely three-way outcome in the unrestricted model. No empirical occurrence of these distributions is claimed.

# 5. Measuring ambiguity in an evaluation system

## 5.1 Sharp identified intervals

A practical audit does not require collecting every possible interaction. Rather, one can determine how much ambiguity remains under the currently available indicators.

Let Ω be a finite set of feasible action profiles. Let M be the matrix whose rows are the observed functions of a profile, including a constant-one row, and whose columns are indexed by Ω. In particular, for the low-order moment model the rows are χ_S for |S|≤k. Let m denote the vector of observed expectations. The admissible distributions are

```math
\mathcal P_M(m)=\{p\ge0:Mp=m\},
```

where the constant row of M ensures that p has total mass one. Suppose this set is nonempty. The value vector W is restricted to Ω.

**Definition 2 (Identification width).** Define the sharp lower and upper bounds and their difference:

```math
\begin{aligned}
L_M(m)&=\min_{p\in\mathcal P_M(m)}W^\top p,\\
U_M(m)&=\max_{p\in\mathcal P_M(m)}W^\top p,\\
B_M(m)&=U_M(m)-L_M(m).
\end{aligned}
```

All compatible expectations lie in [L_M,U_M]. Both extrema are attained because the feasible set is a nonempty closed subset of the probability simplex. For logical events these are classical sharp probability bounds in the tradition of Hailperin [14]. Adding valid measurement constraints weakly raises the lower bound and weakly lowers the upper bound at compatible observations. In the two-unit example, the width is 0.5 using local rates; observing the same-case joint completion rate reduces it to zero.

**Proposition 2 (Dual certificates).** By linear-programming strong duality,

```math
L_M(m)=\max_{\lambda:M^\top\lambda\le W}\lambda^\top m,\qquad
U_M(m)=\min_{\lambda:M^\top\lambda\ge W}\lambda^\top m.
```

The coefficient vector λ specifies a linear combination of observed functions that bounds the target value state by state. Thus a dashboard can be interpreted as a collection of possible certificates for organizational value. A linear combination that does not satisfy the statewise inequality is not such a certificate.

Identification width is not the observed outcome gap and is not an estimate of economic loss. A narrow interval may coexist with severe incentive conflicts; a wide interval may coexist with excellent actual outcomes.

## 5.2 When is a set of indicators sufficient under workflow constraints?

**Corollary 1.** Over all probability distributions on Ω, the expected value is determined by the selected indicators if and only if W belongs to the row space of M.

If W=Mᵀλ, then Wᵀp=λᵀMp. Conversely, if W is not in the row space, there exists v in the null space of M with Wᵀv≠0. The constant row forces the entries of v to sum to zero. Scaling its positive and negative parts by their common total mass gives two probability distributions with equal measurements and unequal value. ∎

Unlike Proposition 1, this criterion applies to an arbitrary finite feasible set and arbitrary fixed measurement functions. It motivates validating the workflow before designing a dashboard.

## 5.3 A worst-case yardstick for metric selection

The realized width B_M(m) depends on which outcomes have actually been observed. To compare candidate dashboards before collecting data, define the worst-case width over all feasible observation vectors,

```math
\overline B(M)=\max_{m:\mathcal P_M(m)\ne\varnothing}B_M(m).
```

**Corollary 2 (Uniform approximation).**

```math
\overline B(M)=2\min_\lambda\|W-M^\top\lambda\|_\infty.
```

**Proof.** The difference v=p−q of two probability distributions satisfying Mp=Mq belongs to {v: Mv=0, ||v||_1≤2}. Conversely, each such v has positive and negative parts with equal masses t≤1. Adding the same probability mass of size 1−t to both parts realizes v as a difference of two distributions sharing the measurements. Therefore

```math
\overline B(M)=\max_{Mv=0,\,\|v\|_1\le2}W^\top v
=2\min_\lambda\|W-M^\top\lambda\|_\infty.
```

The last equality is standard finite-dimensional ℓ_1/ℓ_∞ linear-programming duality. ∎

This corollary provides a common scale for comparing dashboards and is not a new approximation theorem. If candidate metric j has a governance and implementation cost d_j, a proposed design problem is to minimize the worst-case width subject to a measurement budget:

```math
\min_{J:\,\sum_{j\in J}d_j\le B}\overline B(M_J).
```

The constant row is always retained. The budget B and the costs d_j must be measured or agreed upon rather than selected to rationalize a particular dashboard. The resulting worst-case width and actual width answer different questions.

### 5.3.1 Complementarity and failure of greedy metric selection

A dashboard designer might select one metric at a time, choosing the affordable metric that yields the largest immediate decrease in worst-case identification width. Although the reduction is monotone under the addition of valid metrics, it is not necessarily submodular.

**Proposition 2a (Failure of one-at-a-time selection).** Let all eight states of (D,S,Z) ∈ {0,1}³ be feasible, let W=DS, and let the three candidate measurement functions be D, S, and T=(1+ε)W+Z, where 0<ε<1. Each reports only its expectation and has unit cost. The constant row is always known, and at most two metrics can be selected. Define the reduction in worst-case width as

```math
F(J)=\overline B(M_\varnothing)-\overline B(M_J).
```

There is no positive uniform constant approximation guarantee for the reduction achieved by greedy selection maximizing the immediate marginal gain at each step.

**Proof.** Without measurements, or with either D or S alone, the worst-case width is one. For D alone, set D=1 in both distributions and vary S between zero and one; the case of S alone is symmetric. Observing both D and S gives the Fréchet bounds in Section 4.1. If their means sum to no more than one, the width is at most the smaller mean, which is at most one half. Otherwise it is one minus the larger mean, again at most one half. With both means equal to one half, a perfectly matched pair and a perfectly mismatched pair attain the two endpoints. Thus the worst-case width is exactly one half.

Equality of the expectation of T implies

```math
(1+\varepsilon)(\mathbb E_P[W]-\mathbb E_Q[W])=\mathbb E_Q[Z]-\mathbb E_P[Z],
```

so the absolute difference in expected W is at most 1/(1+ε). This bound is attained even with D identically one in both populations: the first has S=0 and Z=1, while the second has Z=0 and S=1 with probability 1/(1+ε), and S=0 otherwise. The mean of T is one in both populations. The same construction witnesses the bound for T alone and {D,T}; symmetry gives the same result for {S,T}.

The resulting widths (including the normalization row) are

| Selected functions | Worst-case width | Width for ε=0.1 |
|---|---:|---:|
| None | 1 | 1.0000 |
| D alone or S alone | 1 | 1.0000 |
| T alone | 1/(1+ε) | 0.9091 |
| D and S | 1/2 | 0.5000 |
| D and T, or S and T | 1/(1+ε) | 0.9091 |

Greedy selection strictly prefers T at its first step and obtains no further reduction. Since ε<1, the optimal pair is {D,S}. Therefore

```math
F(J_{\mathrm{greedy}})=\frac{\varepsilon}{1+\varepsilon},\qquad
F(J^*)=\frac12,\qquad
\frac{F(J_{\mathrm{greedy}})}{F(J^*)}=\frac{2\varepsilon}{1+\varepsilon}\longrightarrow0
\quad (\varepsilon\downarrow0).
```

Moreover, the marginal gain of adding S increases from zero at the empty set to one half after D has been selected, which violates submodularity. The sum of individual gains for the pair {D,S} is zero while their joint gain is positive; the corresponding submodularity ratio is zero. ∎

For ε=0.1 the reduction is about 9.09 percentage points for greedy selection, compared with 50 percentage points for the optimal pair. Their ratio is about 18.18%. Appendix A cross-checks all 1,560,780 count vectors on a 22-case grid, using the integer-scaled metric 11DS+10Z; all seven widths agree with the analytic result. The computation is a finite synthetic check, not empirical evidence or a substitute for the population proof.

The example models development and security readiness, and a hypothetical contemporaneous composite score that mixes true joint readiness with another binary activity variable Z of unrestricted dependence. It assumes that only the aggregates of the candidate measurements are accessible; the components of the composite are not separately observed. If a same-case joined metric W is feasible, it should also be included in the candidate set at its actual implementation and governance cost; observing W directly eliminates the identification width. We do not assume this score is available as a prospective predictor of a later outcome.

For a budget of two equal-cost measurements, evaluating all affordable singletons and pairs is exact, requiring only a quadratic number of subset-width evaluations in the number of candidates. This does not guarantee optimality for a larger budget. Workflow restrictions, observation error, measurement cost, and distributional assumptions may alter the ranking or permit useful greedy heuristics. The result is specific to worst-case identification-width reduction; it is not a claim that information complementarity is a new phenomenon [16–18]. It also does not establish that better measurement changes incentives or improves actual outcomes.

## 5.4 Process constraints may eliminate a metric

Use 0/1 rather than ±1 notation for the three readiness variables D, S, O, and set W=DSO. Readiness always refers to the same case and the same version at a specified time. Without workflow restrictions, the second-order marginals in Section 4.4 identify W only within [0,0.25]. The bounds are sharp: the two parity distributions attain them.

Now consider two hypothetical workflows.

If operational readiness implies development completion (O≤D), then W=SO on every feasible state. A security–operations joint rate already identifies the target; a three-way metric is redundant.

If operational readiness implies security approval, which in turn implies development completion (O≤S≤D), then W=O. A single operations rate is sufficient. The latter conclusion applies only to the defined readiness target; it does not, for example, guarantee later customer adoption or a successful rollout.

| Feasible workflow | Value identity | Sufficient observed function |
|---|---|---|
| Unrestricted | DSO | Joint three-way readiness |
| O ≤ D | SO | Joint security and operations readiness |
| O ≤ S ≤ D | O | Operations readiness rate |

These identities can be checked by enumeration of the feasible states (Appendix A). An actual workflow may violate the simplifying restrictions through asynchronous updates, stale approvals, missing observations, or approvals of a different release version. Accordingly, the first audit step is to validate event lineage and feasible states, not to add more performance indicators. This is a concrete implication of the proposed framework: high-order metrics should be collected only when existing metrics and validated process constraints cannot identify the target adequately.

# 6. The geometry and cost of synchronization

## 6.1 Communication model

Represent the organization by a weighted directed graph G=(N,E,c). Vertices are units or shared information platforms. An edge is an authorized information path with marginal cost c_e≥0 per transmitted bit. A shortest-path cost gives a directed distance when a path exists. Any conversion from bits to review time or money is an empirical modeling assumption; real communication may have fixed attention, interpretation, and verification costs.

There is a finite random case variable Θ. Unit i initially holds side information S_i and must recover a specified decision-relevant quantity Z_i=f_i(Θ), such as an accepted release version or an approval status. This requirement does not imply that every unit must receive all information.

Consider deterministic, error-free protocols with a fixed communication schedule and a fixed total bit length b_e on each directed edge. A unit processes its initial information and its received messages. Timing, the presence or absence of messages, and the schedule do not convey additional free information. The success criterion is correct recovery of each required Z_i. This idealized model is deliberately restricted; it excludes many real coordination costs.

## 6.2 Proposition 3: an information cut bound

For a nonempty vertex set D⊆N, let S_D and Z_D denote the tuples of initial information and required quantities of the units inside D. Entropy H is measured in bits. Define δ⁻(D) as the set of edges directed from outside D into D.

**Proposition 3.** Every successful fixed-length, error-free protocol satisfies

```math
\sum_{e\in\delta^-(D)} b_e\ge H(Z_D\mid S_D).
```

**Proof.** Regard the vertices in D as a single cooperating receiver. It can reconstruct its own internal computation and communication from S_D and the incoming transcript M_D under the fixed protocol. Exact recovery implies H(Z_D|S_D,M_D)=0. Hence

```math
\begin{aligned}
H(Z_D\mid S_D)&=I(Z_D;M_D\mid S_D)\\
&\le H(M_D)\le\sum_{e\in\delta^-(D)}b_e.
\end{aligned}
```

The final inequality is the maximum entropy of a fixed-length binary transcript. ∎

An immediate relaxation of the minimum resource cost is the linear program

```math
\begin{aligned}
C_{\mathrm{LB}}=\min_{b_e\ge0}\ &\sum_{e\in E}c_e b_e\\
\text{s.t. }& \sum_{e\in\delta^-(D)} b_e\ge H(Z_D\mid S_D)
\quad(\varnothing\ne D\subseteq N).
\end{aligned}
```

Every successful protocol's cost is at least C_LB. The bound follows from the standard cut argument, in the spirit of network information and function computation [8,11]. It need not be achievable in an arbitrary network; real-valued bit allocations, edge constraints, processing requirements, and coding restrictions matter.

## 6.3 Worked example: a common decision bit

A development unit knows a uniform binary decision Z. Security and operations have no initial information about it, and both must recover it. Communication occurs only along the chain development→security→operations, with unit cost per transmitted bit.

```mermaid
flowchart LR
    D[Development: owns Z] -->|1 bit, cost 1| S[Security]
    S -->|1 bit, cost 1| O[Operations]
```

The cut {security, operations} requires at least one bit entering from development; the cut {operations} requires at least one bit entering from security. The lower bound is 2. Simply forwarding the bit once on each edge costs 2, so the lower bound is tight for this chain. A fixed protocol that repeats both transmissions costs 4 and has an improvement opportunity of 2 under these assumptions.

A real confirmation may have independent value for verification, authorization, or auditability. It would be invalid to declare it unnecessary solely because the recipient already received the decision bit. A shared data platform may change the communication graph and initial information; its maintenance, accuracy, and access control must be accounted for.

## 6.4 Bounding the improvement opportunity

For a fixed graph, information requirement, and success condition, suppose C_obs is the cost of the observed feasible protocol, C_LB the theoretical lower bound, and C_UB the cost of a feasible alternative. Then

```math
\max(0,C_{\mathrm{obs}}-C_{\mathrm{UB}})
\le C_{\mathrm{obs}}-C_{\min}
\le C_{\mathrm{obs}}-C_{\mathrm{LB}}.
```

The difference between observed cost and a theoretical lower bound is an upper bound on potential savings, not proof that this much waste can be removed. A feasible alternative provides a lower bound on attainable improvement. Comparing protocols with different required information, error tolerance, or governance constraints requires adjusting the model rather than silently relaxing the success condition.

# 7. Integrating incentives and organizational design

## 7.1 Aligning unilateral incentives

Suppose that organizational value is observable and that the following effective payoff can be implemented, including the relevant private costs. For fixed baseline action a_i⁰ and positive α_i, define

```math
R'_i(a)=\alpha_i\{W(a)-W(a_i^0,a_{-i})\}.
```

**Proposition 4.** Under this payoff, Δ_i R′_i/α_i=Δ_i W for every fixed a_{−i}; hence the local incentive gap is identically zero. The proof follows immediately by subtracting the two unilateral payoffs: the baseline term cancels. This constructs a weighted potential game [7] and is a form of baseline-subtracted difference reward [15].

Local alignment does not ensure global optimality. Suppose all three units must be ready for a release worth one and each readiness action costs c∈(0,1/3). Writing x_i∈{0,1}, net organizational value is W=x_1x_2x_3−c(x_1+x_2+x_3). All units ready yields 1−3c>0. Yet when all units are not ready, a unilateral readiness action incurs a cost with no benefit. The all-not-ready profile is a strict local equilibrium under the aligned payoffs. Coordinated commitment or a different transition mechanism is required to reach the better outcome.

Such effective payoffs may be infeasible as real compensation contracts. Counterfactual baseline values, risk preferences, private costs, budget constraints, noncontractible outcomes, and measurement errors must be considered. Cross-functional outcome indicators, aligned evaluation windows, and shared responsibility are possible interventions, not automatic solutions.

## 7.2 A joint design problem

Let R specify an evaluation system, G the communication architecture, and π a feasible protocol for coordination and decisions. Let P_{R,G,π} denote the induced distribution of actions under a specified behavioral model or an empirically estimated response. We do not assume that the designer can freely choose this distribution.

For λ≥0 converting communication cost into the unit of organizational value, and implementation cost K, one may consider the design objective

```math
\max_{(R,G,\pi)\in\mathcal F}
\left\{\mathbb{E}_{P_{R,G,\pi}}[W]-\lambda C(G,\pi)-K(R,G,\pi)\right\}.
```

The feasible set includes budgets, mandatory safety and legal constraints, access control, privacy, and necessary independence between roles. Without a behavioral model and credible cost calibration, the objective is a design formulation, not a solved optimization problem.

AI-assisted coordination is one possible intervention. It may standardize case identifiers and review outcomes, route changes in approval status, or reduce search and interpretation time. It can also propagate incorrect or stale states, overload recipients, or shift work to other teams. Comparisons should hold the decision requirement and quality standard fixed, and include the operating costs and governance of the communication system.

# 8. Empirical evaluation

## 8.1 Unit of analysis and data

A first application could be a software-release workflow with development, security, and operations. The unit of analysis is the case and version, not the individual employee. Define the eligible population, observation and follow-up windows, readiness criteria, and lineage rules before measuring the indicators.

| Variable | Operational definition |
|---|---|
| Case/version identifier | Identifies the same case and release version across teams |
| a_1, a_2, a_3 | Recorded readiness states and timestamps |
| W | Agreed outcome value and resource costs; quality constraints |
| R_i | Evaluation rules and, where estimable, behavioral incentives |
| S_i, Z_i | Initially available and decision-required information |
| c_e, C_obs | Communication effort, verification, waiting, and rework, recorded separately |
| Context s | Complexity, dependency count, regulation, priority, time period |

Do not equate waiting time with labor cost. Missing or unobserved status must not be coded as known non-readiness. Audit the source and version lineage of each event before imposing process restrictions. Apply data minimization, access controls, aggregation, and retention limits. The framework diagnoses systems and processes; it is not an individual surveillance or employee-ranking tool.

With small samples, higher-order moments are noisy. Begin with three binary units (eight profiles); estimate uncertainty intervals and report sparse cells. More complex workflows may require restricting interactions using their task dependency structure, or regularized or hierarchical estimation. If moment estimates are uncertain, enlarge the constraint set in the linear programs by jointly valid confidence regions rather than treating sample proportions as exact population expectations.

## 8.2 Pre-specified hypotheses

**H1 (Incremental information value).** For a decision-time cutoff, models using valid joint readiness information improve prediction of a later, independently recorded organizational outcome relative to models using only local indicators. Compare first-order, second-order, and higher-order models on held-out future cases using error, log loss, and calibration. If joint information does not improve prediction, the empirical claim of additional value in the studied workflow is not supported. The contemporaneous AND of the exact flags must not be the prediction endpoint; it is a descriptive audit target. A suitable future endpoint might be release by a pre-specified deadline without rollback within a pre-specified window, independently sourced. Prediction and identification are different tasks.

**H2 (Collective incentive effect).** Under comparable resource and role conditions, adding a case-level collective outcome indicator improves joint readiness and organizational value without degrading pre-specified quality or safety outcomes. An observed association alone does not establish this causal claim.

**H3 (Synchronization effect).** Accurate, access-controlled shared information reduces human re-verification effort or waiting time while preserving comparable decision quality and organizational outcomes. Test whether the stylized communication model explains observed effort. If not, consider fixed setup costs, verification requirements, attention constraints, or information reliability.

## 8.3 Intervention and evaluation design

Consider a 2×2 design: current evaluation versus an additional collective outcome measure, crossed with current information sharing versus a common case-state mechanism. Begin with shadow metrics or simulations before any real compensation changes. Where team-level assignment is feasible, consider cluster randomization and explicitly check interference across cases and teams. If randomization is infeasible, use staged implementation and comparable groups, assess pre-trends and confounders, and avoid attributing observational differences to the intervention without sufficient assumptions.

Primary endpoints are agreed organizational value or on-time safe release and coordination cost, with person-hours and elapsed waiting reported separately. Secondary measures include identification width, joint readiness, predictive performance, quality, safety, and rework. Determine sample size from prior variability, clustering, and a pre-specified minimum effect. Report effect estimates and uncertainty, adherence, missingness, and attrition.

An AI intervention must retain authorization boundaries and confidentiality. Audit whether a decrease in coordination work for one unit merely transfers that work to another. No employer data or actual human evaluation data are required for the synthetic theoretical examples.

# 9. Limitations and research directions

First, W is an agreed modeled objective rather than an objectively unique measure of an organization's true value. Short-term profit, long-term quality, and safety may require multiple objectives, Pareto comparisons, and mandatory constraints. Second, high-order dependence in the action distribution differs from high-order interaction in the value function. Valid process restrictions or stable distributions may make low-order measurement sufficient even when the unrestricted function has high degree. Third, the communication bound is a mathematical result for fixed-length, error-free information recovery, not a measured bound on meetings, psychological effort, or real engineering labor. Those costs need independent calibration and validation.

Further directions include sparse task-dependency tensor models, general finite or continuous actions, statistically robust identification intervals, invariance under organizational regrouping, and cost–accuracy trade-offs under imperfect information. It is open within the proposed organizational model whether coordination cost should be additive across independent cases or subadditive when cases share infrastructure and knowledge. A useful axiomatic geometry must be motivated by operationally meaningful properties, not inferred from arithmetic tensor geometry.

A systematic literature review and independent proof audit are needed before asserting scholarly novelty of the integrated framework. No empirical results or peer-review status are claimed.

# 10. Conclusion

A local KPI can be useful while remaining insufficient to identify collective value. In a finite binary model, the degree of the value function determines whether all low-order marginals suffice under unrestricted action distributions. More generally, workflow restrictions and measurable functions determine identification through their row space. Sharp intervals and uniform approximation provide complementary criteria for evaluating candidate dashboards. Because complementary measurements can make greedy selection arbitrarily inefficient in terms of width reduction, candidate bundles should be compared rather than screened solely by their individual gains. A separate communication model gives a lower bound on the resources needed to recover decision-relevant information. Aligned incentives do not by themselves solve a coordination problem.

The practical proposal is to audit the evaluation system rather than automatically add more metrics or blame individual workers: validate the joint process and its constraints, determine which outcomes the observed measures identify, locate misaligned incentives, and bound the attainable reduction in coordination cost. The framework provides explicit theoretical statements and falsifiable empirical hypotheses for this purpose.

# References

[1] Holmström, B. (1982). Moral Hazard in Teams. *The Bell Journal of Economics*, 13(2), 324–340. [DOI](https://doi.org/10.2307/3003457)

[2] Holmström, B., & Milgrom, P. (1991). Multitask Principal–Agent Analyses: Incentive Contracts, Asset Ownership, and Job Design. *Journal of Law, Economics, & Organization*, 7, 24–52. [DOI](https://doi.org/10.1093/jleo/7.special_issue.24)

[3] Milgrom, P., & Roberts, J. (1990). The Economics of Modern Manufacturing: Technology, Strategy, and Organization. *American Economic Review*, 80(3), 511–528. [Author's copy](https://web.stanford.edu/~milgrom/publishedarticles/The%20Economics%20of%20Modern%20Manufacturing.pdf)

[4] Radner, R. (1962). Team Decision Problems. *The Annals of Mathematical Statistics*, 33(3), 857–881. [DOI](https://doi.org/10.1214/aoms/1177704455)

[5] Garicano, L. (2000). Hierarchies and the Organization of Knowledge in Production. *Journal of Political Economy*, 108(5), 874–904. [DOI](https://doi.org/10.1086/317671)

[6] Amari, S. (2001). Information Geometry on Hierarchy of Probability Distributions. *IEEE Transactions on Information Theory*, 47(5), 1701–1711. [DOI](https://doi.org/10.1109/18.930911)

[7] Monderer, D., & Shapley, L. S. (1996). Potential Games. *Games and Economic Behavior*, 14(1), 124–143. [DOI](https://doi.org/10.1006/game.1996.0044)

[8] Ahlswede, R., Cai, N., Li, S.-Y. R., & Yeung, R. W. (2000). Network Information Flow. *IEEE Transactions on Information Theory*, 46(4), 1204–1216. [DOI](https://doi.org/10.1109/18.850663)

[9] Eto, T. (2026). The Integers We Thought We Knew: Arithmetic Tensor Geometry through the Proofs of Alpöge and OpenAI. arXiv:2612.39031v1 (unrefereed preprint, submitted December 23, 2026). [arXiv](https://arxiv.org/abs/2612.39031)

[10] Baker, G. P. (1992). Incentive Contracts and Performance Measurement. *Journal of Political Economy*, 100(3), 598–614. [DOI](https://doi.org/10.1086/261831)

[11] Appuswamy, R., Franceschetti, M., Karamchandani, N., & Zeger, K. (2009; revised 2010). Network Coding for Computing: Cut-Set Bounds. [arXiv:0912.2820v3](https://arxiv.org/abs/0912.2820); [journal DOI](https://doi.org/10.1109/TIT.2010.2095070)

[12] O'Donnell, R. (2014). *Analysis of Boolean Functions*. Cambridge University Press. [DOI](https://doi.org/10.1017/CBO9781139814782)

[13] Manski, C. F. (2003). *Partial Identification of Probability Distributions*. Springer. [DOI](https://doi.org/10.1007/b97478)

[14] Hailperin, T. (1965). Best Possible Inequalities for the Probability of a Logical Function of Events. *The American Mathematical Monthly*, 72(4), 343–359. [DOI](https://doi.org/10.1080/00029890.1965.11970533)

[15] Wolpert, D. H., & Tumer, K. (2001). Optimal Payoff Functions for Members of Collectives. *Advances in Complex Systems*. [DOI](https://doi.org/10.1142/S0219525901000188)

[16] Krause, A., & Guestrin, C. (2005). Near-optimal Nonmyopic Value of Information in Graphical Models. *Proceedings of UAI 2005*. [Author's copy](https://www.cs.cmu.edu/~guestrin/Publications/UAI2005/uai2005.pdf)

[17] Chen, Y., & Waggoner, B. (2016). Informational Substitutes. *FOCS 2016*. [Full version, arXiv:1703.08636 (2017)](https://arxiv.org/abs/1703.08636)

[18] Das, A., & Kempe, D. (2018). Approximate Submodularity and its Applications: Subset Selection, Sparse Approximation and Dictionary Selection. *Journal of Machine Learning Research*, 19(3), 1–34. [Article](https://jmlr.org/papers/v19/16-534.html)

# Appendix A. Reproducible synthetic enumeration

## A.1 Original binary and workflow examples

The following minimal Python program enumerates all eight binary profiles for Section 4.4 and verifies the identities in Section 5.4. A separate verification program checks Proposition 2a. Neither uses empirical data.

```python
from itertools import product, combinations
from math import prod

states = list(product((-1, 1), repeat=3))
for sign in (1, -1):
    p = [(1 + sign * prod(a)) / 8 for a in states]
    assert sum(p) == 1
    moments = {
        S: sum(w * prod(a[i] for i in S) for a, w in zip(states, p))
        for k in (1, 2, 3)
        for S in combinations(range(3), k)
    }
    value = sum(w for a, w in zip(states, p) if a == (1, 1, 1))
    assert all(v == 0 for S, v in moments.items() if len(S) <= 2)
    assert moments[(0, 1, 2)] == sign
    assert value == (0.25 if sign == 1 else 0)
    print(sign, moments, value)

binary = list(product((0, 1), repeat=3))
for d, s, o in binary:
    if o <= d:
        assert d*s*o == s*o
    if o <= s <= d:
        assert d*s*o == o
```

## A.2 Exact finite-grid check of Proposition 2a

Run the separate [Python verification script](code/check_greedy.py) with Python 3 (standard library only):

```sh
python3 code/check_greedy.py
```

For ε=0.1, compute integer aggregates of D, S, and 11DS+10Z over 22 cases. The exact enumeration groups every nonnegative eight-cell integer count vector summing to 22 by each subset of reported aggregates and maximizes the difference in the W count within each group. It checks C(29,7)=1,560,780 count vectors and the following exact widths, ordered as none, D, S, T, DS, DT, ST:

```text
22/22, 22/22, 22/22, 20/22, 11/22, 20/22, 20/22
```

The finite-grid verification agrees with the population bounds in Proposition 2a.

# Appendix B. Research status

The examples can be reproduced without proprietary data. Future work includes a targeted novelty review, independent scrutiny of the proofs and assumptions, and evaluation with appropriately authorized data. The manuscript reports no empirical results.

