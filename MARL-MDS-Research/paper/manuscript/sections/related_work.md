# 2. Related Work

Encoder-decoder summarization systems provide important baselines. BART
uses denoising sequence-to-sequence pretraining [Lewis2020]; PEGASUS uses
gap-sentence generation [Zhang2020]; T5 formulates language tasks as text
generation [Raffel2020]. LED and BigBird address long-document context
through more efficient attention [Beltagy2020,Zaheer2020]. PRIMERA provides
multi-document pretraining by entity-based sentence masking [Xiao2022].
The published Multi-News dataset is a multi-document summarization resource
[Fabbri2019], but that fact does not independently verify the provenance or
cluster/gold linkage of prepared files in this checkout. NewsSumm is the
roadmap-primary Indian-English target [Motghare2025]. A prior publication
describes IndoSumm and CoheraText [MotghareAgarwalAgrawal2026]; its data and
results are prior work, not MARL-MDS evidence. `SAGE-MDS RL` and
`CoheraText-RL` are historical roadmap aliases; this manuscript uses only
the current model name MARL-MDS.

The Crossref record for the cited prior article lists Manish Motghare,
Megha Agarwal, and Avinash Agrawal as its authors, reports affiliations
there to Nagpur University and Stanford University, and records Suvidha
Foundation NGO as a funder. This metadata describes that prior article only;
it does not establish this manuscript's authors, affiliations, or funding.

PPO is a clipped policy-gradient method [Schulman2017]. Repository RL
utilities do not constitute a verified PPO run: no training factory wires
the production A1/A2/A3 inference flow to learned policies, no MARL-MDS
checkpoint exists, and SFT/KL anchoring is disabled. The repository makes
no established empirical or novelty claim.