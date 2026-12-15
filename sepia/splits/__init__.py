"""Provide existing split assignments to the runner as lists of sample IDs.

`sepia.splitters` computes assignments; providers here load them from
datasets or manifests, and transforms optionally subsample them.
"""

Split = list[str]
