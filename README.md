# Tensor Geometry of Organizational Coordination

**Daisuke Sato**, Independent Researcher · Working paper v0.3 · December 30, 2026

[Read the paper on GitHub Pages](https://eccyan.github.io/organizational-tensor-geometry/) · [Manuscript source](paper.md) · [Original examples](code/check_examples.py) · [Greedy selection check](code/check_greedy.py) · [Change log](CHANGELOG.md)

This theoretical working paper proposes a framework to audit local incentive alignment, loss of information in KPI projections, and the communication cost of cross-functional coordination. It integrates established mathematical tools; it is not a claimed extension of arithmetic tensor geometry. Synthetic examples only, no empirical results or peer review.

## Reproduce the examples

Requires Python 3. No external dependencies.

```sh
python3 code/check_examples.py
python3 code/check_greedy.py
```

The first program checks the parity construction and workflow-restriction identities; the second checks the greedy metric-selection counterexample over 1,560,780 count vectors.

## Cite

See [CITATION.cff](CITATION.cff). AI assistance is disclosed in the paper.

## Licenses

The paper is CC BY 4.0; verification code is MIT. See [LICENSE.md](LICENSE.md) for scope and links.

