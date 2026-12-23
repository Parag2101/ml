# Human evaluation protocol

## Status

Human evaluation is `Not Run`. No human annotators or labels are available in this
workspace, and automated metrics must not be represented as human judgments.

## Sampling (`Not Run`)

Randomly select test clusters using a pre-registered seed. Draw a stratified
sample by source count and summary length. Do not select examples based on model
outputs or favorable ROUGE values. Withhold all model identities during annotation.

## Units (template only)

Evaluate one cluster-summary pair at a time. Present the source documents and
reference summary together only to a gold adjudicator, not to primary annotators.
The candidate summary and source documents are blinded and randomly ordered.

## Annotation scale

Score each candidate summary on five 5-point Likelihood-to-rating scales:

1. Factual accuracy: 1 = many unsupported/incorrect claims, 5 = no identifiable
   unsupported or contradictory claim.
2. Information coverage: 1 = omits most important events, 5 = covers all important
   event information.
3. Coherence: 1 = disconnected or contradictory, 5 = coherent and organized.
4. Conciseness: 1 = severe repetition or irrelevant detail, 5 = appropriately
   concise.
5. Overall usefulness: 1 = unusable, 5 = publication-ready with the given sources.

Annotators may provide a short error label: hallucinated fact, missing event,
entity error, date/number error, repetition, contradiction, or no error.

## Quality control (`Not Run`)

Use at least two independent annotators for a shared subset, plus a lead adjudicator.
Report Krippendorff's alpha or a suitable ordinal agreement statistic and exclude
no disagreement without adjudication. Measure annotation calibration before study
launch and monitor per-annotator disagreement.

## Releasing labels

Save anonymized model IDs, cluster IDs, source IDs, ratings, rationales,
timestamps, and software/schema versions. Do not report aggregate human scores
without sample size and confidence intervals.
