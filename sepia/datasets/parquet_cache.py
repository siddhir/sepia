"""
Per-process LRU cache of parquet payload columns, for the online datasets.

The online datasets that keep one parquet per patient, case or ROI
(`endonuke`, `ftu`, `pan_tumor_tlymph`, `patherea`, `precise`,
`rumc_pdl1`) read a tile's parquet whole on first access and decode one
tile per call. Keeping only the last parquet works when the loader walks
one parquet's tiles consecutively; under the iid shuffle every entry
trains with, nearly every tile would re-read a whole parquet.

The cache holds the payload columns still encoded, as zero-copy arrow views:
a parquet costs about what it does on disk (PNG and JPEG bytes do not
compress further), where decoded tiles would cost several times that.
"""

import os
from collections import OrderedDict
from collections.abc import Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

#: Default bound of one process's cache, in encoded bytes. Every process
#: that reads keeps its own cache (the main process with `num_workers=0`,
#: each worker otherwise), and a cache holds more than the bound when the
#: parquet it just read alone exceeds it (see `ParquetColumnCache`). Sized
#: above the train splits of rumc_pdl1, ftu_256_mpp1_hpa and
#: pan_tumor_tlymph read in iid order: rumc_pdl1's, the largest of these,
#: is ~300 MiB of its 393 MiB on the Hub (ftu_256_mpp1_hpa's is ~129 MB,
#: pan_tumor_tlymph's whole release 145 MiB).
CACHE_MAX_BYTES = 512 * 2**20


def _payload(column: pa.ChunkedArray) -> pa.Array:
    """One column as a single array; an HF image struct as its `bytes`."""
    array = column.combine_chunks()
    if (
        pa.types.is_struct(array.type)
        and array.type.get_field_index("bytes") >= 0
    ):
        # Zero-copy view: the struct's `path` field and the table are
        # released once views like this are the only owners.
        return array.field("bytes")
    return array


class ParquetColumnCache:
    """
    Columns of recently read parquets, least recently used first.

    Owned by one process: a forked worker still holding its parent's
    entries empties them on first use, and pickling (spawn workers) drops
    them, so no worker inherits or copies another's.

    `get` returns the `columns`, in that order. `max_bytes` bounds `nbytes`,
    the encoded size of the cached arrays: past it the least recently used
    parquet is evicted, but the parquet just read always stays, so one
    parquet larger than the bound is held alone. A split larger than the
    bound, read in iid order, re-reads evicted parquets; the first eviction
    logs a warning naming `owner` (the dataset class).
    """

    def __init__(
        self,
        columns: Sequence[str],
        max_bytes: int = CACHE_MAX_BYTES,
        owner: str = "dataset",
    ):
        self.columns = tuple(columns)
        self.max_bytes = int(max_bytes)
        self.owner = owner
        self._entries: OrderedDict[str, tuple[pa.Array, ...]] = OrderedDict()
        self.nbytes = 0
        self._pid: int | None = None
        self._warned_eviction = False

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_entries"] = OrderedDict()
        state["nbytes"] = 0
        state["_pid"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        """The cached parquet paths, least recently used first."""
        return iter(self._entries)

    def get(self, path: str) -> tuple[pa.Array, ...]:
        """
        `path`'s payload columns, reading the file on a miss: one array per
        entry of `columns`, indexed by row within the file.
        """
        pid = os.getpid()
        if self._pid != pid:
            self._entries = OrderedDict()
            self.nbytes = 0
            self._pid = pid

        cached = self._entries.get(path)
        if cached is not None:
            self._entries.move_to_end(path)
            return cached

        table = pq.read_table(path, columns=list(self.columns))
        entry = tuple(_payload(table.column(name)) for name in self.columns)
        self._entries[path] = entry
        self.nbytes += sum(array.nbytes for array in entry)

        while self.nbytes > self.max_bytes and len(self._entries) > 1:
            evicted, arrays = self._entries.popitem(last=False)
            self.nbytes -= sum(array.nbytes for array in arrays)
            if not self._warned_eviction:
                self._warned_eviction = True
                logger.warning(
                    f"{self.owner} parquet cache is over "
                    f"{self.max_bytes:,} bytes and evicted {evicted}; in iid "
                    "order every evicted parquet is read again when its "
                    "next tile comes up. Raise `cache_max_bytes` if this "
                    "split is meant to fit."
                )
        return entry
