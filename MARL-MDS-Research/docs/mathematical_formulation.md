# Executable mathematical formulation

The equations below describe the current deterministic baseline implementation.
They are not experimental claims and do not imply trained policies.

## Sentence salience and budgeted packing (A1)

For sentence \(s_i\), let \(e_i\) be its normalized encoder vector, \(c_i\) its
cosine centrality to the mean evidence vector, \(p_i=1/(1+i/N)\) its lead-position
prior, and \(f_i\) its normalized count of date/number/entity-like tokens. The
implemented score is

\[
q_i = 0.60\,\hat c_i + 0.20\,p_i + 0.20\,\hat f_i.
\]

Before selection, sentences whose cosine similarity to a kept, higher-ranked
sentence is at least \(\tau\) are filtered as redundant. With token cost \(l_i\),
source \(u_i\), source-diversity bonus \(\delta\), and remaining budget \(B\), the
greedy baseline repeatedly selects

\[
i^*=\arg\max_{i:l_i\le B}
\frac{q_i + \delta\,\mathbf{1}[u_i\text{ not yet represented}]}{l_i},
\qquad B\leftarrow B-l_{i^*}.
\]

This is a deterministic heuristic. An actor-critic policy can instead supply actions
through the same policy decision API; there is no policy-gradient or critic update in
this branch.

## Cross-document attention (A2)

For normalized sentence representations \(q_i,k_j\), only evidence from a different
document is eligible:

\[
a_{ij}=\operatorname{softmax}_{j:d_i\ne d_j}
\left(\frac{\cos(q_i,k_j)}{T}\right), \quad
h_i=\sum_j a_{ij}v_j.
\]

If a row has no cross-document key (including single-document examples), its attention
is the identity. Implementation: `cross_document_attention`.

## Entity alignment and temporal features (A2)

Surface forms are aligned by exact Unicode case-folded string:
\[
\mathcal{M}(x)=\{m:\operatorname{casefold}(surface(m))=
\operatorname{casefold}(x)\}.
\]
This does not resolve aliases or coreference. Publication dates are parsed when
possible and normalized to a relative day offset; sentence order is preserved as a
separate positional feature. Numeric disagreements are flagged only as unresolved,
low-confidence candidates. Distinct dates are explicitly treated as possible
temporal change.

## Evidence fusion (A2)

Each fused row retains its original sentence/document/source/date and attention links:
\[
z_i=(h_i,\;position_i,\;provenance_i,\;\{(j,a_{ij}):a_{ij}>0\}).
\]
The pooled context is the mean of \(h_i\); provenance is not discarded.

## Generator policy (A3)

The pretrained generator implements the conditional policy
\[
\pi_\theta(y\mid z)=\prod_t p_\theta(y_t\mid y_{<t},\operatorname{serialize}(z)).
\]
No policy weights are updated by this project. The explicit offline fallback copies
whole evidence sentences and is not an abstractive generator.

## Shared cooperative objective (Agent 3 interface only)

An eventual cooperative objective may be represented as
\[
J(\theta)=\mathbb{E}_{\pi_\theta}\left[
w_R R_{\mathrm{ROUGE}}+w_B R_{\mathrm{BERTScore}}+
w_F R_{\mathrm{fact}}+w_C R_{\mathrm{coverage}}
-w_D P_{\mathrm{redundancy}}-w_L P_{\mathrm{length}}\right].
\]
All weights, baseline estimators, credit assignment, normalization and optimization
are Agent 3 decisions. This repository implements component interfaces only; it does
not calculate unavailable factuality/BERTScore components or optimize this objective.

## PD-RoPE status

PD-RoPE is not implemented because no verified formulation is established in this
repository. There is no claim that standard RoPE, date embeddings, or the positional
features above are PD-RoPE.
