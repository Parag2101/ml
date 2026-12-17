# 2. Related Work

Encoder-decoder summarization systems provide important baselines. BART
uses denoising sequence-to-sequence pretraining [Lewis2020]; PEGASUS uses
gap-sentence generation [Zhang2020]; T5 formulates language tasks as text
generation [Raffel2020]. LED and BigBird address long-document context
through more efficient attention [Beltagy2020,Zaheer2020]. PRIMERA provides
multi-document pretraining by entity-based sentence masking [Xiao2022].
Multi-News is a verified multi-document dataset with explicit source groups
[Fabbri2019], unlike the released NewsSumm schema.

PPO is a clipped policy-gradient method for stable language or control
optimization [Schulman2017]. However, the repository implements PPO
interfaces only; it does not include a completed training run. The
contribution therefore is architectural and methodological rather than an
established empirical advance.