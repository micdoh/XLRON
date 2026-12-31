"""Root pytest configuration.

Test modules often import jax before xlron, so set xlron's JAX runtime default
here, before any test module is collected (see xlron/__init__.py).

The suite's time is dominated by XLA compilation, so tests also default to a
persistent compilation cache in ``.jax_cache/`` at the repository root: a
repeat run reuses every executable whose program, flags and jax version are
unchanged. Set ``JAX_COMPILATION_CACHE_DIR`` to move it, or
``JAX_ENABLE_COMPILATION_CACHE=false`` to switch it off.
"""

import ctypes
import gc
import os
import pathlib
import zlib

import pytest

from xlron.train.compilation import merge_xla_flags

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR", str(pathlib.Path(__file__).parent / ".jax_cache")
)
# Test programs are small; most compile in well under jax's 1 s default.
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")


# Test programs run for milliseconds and compile for seconds, so XLA:CPU's optimisation
# passes cost more than they save. A flag in XLA_FLAGS wins.
if os.environ.get("JAX_PLATFORMS") == "cpu" or not pathlib.Path("/dev/nvidiactl").exists():
    os.environ["XLA_FLAGS"] = merge_xla_flags(
        os.environ.get("XLA_FLAGS", ""), ("--xla_backend_optimization_level=0",), override=False
    )
# Tracing makes millions of small objects that die by reference count; at the default
# thresholds the cyclic collector scans them over and over.
gc.set_threshold(100_000, 50, 1000)

# A worker that keeps every test's executables outgrows its share of the runner's memory.
_MAX_RSS_BYTES = int(os.environ.get("XLRON_TEST_MAX_RSS_BYTES", str(2500 * 2**20)))
_STATM = pathlib.Path("/proc/self/statm")


@pytest.fixture(autouse=True)
def _bounded_executable_cache():
    """Drop jax's in-memory caches after a test that leaves the process too large."""
    yield
    if not _STATM.exists():
        return
    if int(_STATM.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") > _MAX_RSS_BYTES:
        import jax

        jax.clear_caches()
        gc.collect()
        # Without this glibc keeps the freed memory.
        ctypes.CDLL(None).malloc_trim(0)


def _in_shard(nodeid, shard):
    """Whether a test runs in shard "i/n". A test function's cases stay together, because
    they often share a compiled program."""
    index, count = map(int, shard.split("/"))
    if not 1 <= index <= count:
        raise pytest.UsageError(f"XLRON_TEST_SHARD={shard}: expected i/n with 1 <= i <= n")
    return zlib.crc32(nodeid.split("[")[0].encode()) % count == index - 1


def pytest_collection_modifyitems(config, items):
    """Keep this shard's tests, and start the long training smoke tests first.

    Under ``pytest -n`` they otherwise start last (``xlron/train`` sorts late)
    and leave the other workers idle while they finish.
    """
    shard = os.environ.get("XLRON_TEST_SHARD")
    if shard:
        items[:] = [item for item in items if _in_shard(item.nodeid, shard)]
    items.sort(key=lambda item: item.get_closest_marker("slow") is None)
