"""
Splitters: the algorithms that compute a split from raw sample info.

Each splitter (`FixedSplitter`, `KFoldSplitter`, ...) takes a list of
sample dicts (`sample_id`, optionally `patient_id`/`label`) and returns a
fresh train/val/test or k-fold assignment -- typically run once, offline,
to produce a manifest. This is upstream of `sepia.splits`, which is the
data-model / provider layer that serves an already-computed split (from a
manifest a splitter wrote, or a fixed/hand-declared one) to the runner at
benchmark time. Splitters decide *how* samples are assigned; `sepia.splits`
just serves the result.
"""
