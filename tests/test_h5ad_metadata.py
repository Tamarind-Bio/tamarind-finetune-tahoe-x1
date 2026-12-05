"""The results.h5ad writer against the dtypes a real uploaded file carries.

Separate file so it runs with only numpy/pandas/anndata installed: it needs no model, no weights and
no GPU, and every repo that vendors this writer carries the same test.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("anndata")



# ---- results.h5ad must survive the user's own cell metadata ---------------------------------------------------

def test_write_outputs_survives_an_object_dtype_obs_column(tmp_path):
    """An object-dtype column in the uploaded file's `obs` used to kill write_h5ad AFTER all the compute.

    `TypeError: Can't implicitly convert non-string objects to strings` -- on the image's own pinned stack
    (pandas 2.2.3, anndata 0.11.4), not only on pandas 3. Ordinary user cell metadata lands in object dtype:
    an annotation mixing strings and numbers, or booleans with a missing value. Every committed fixture uses
    clean dtypes, which is why this was invisible until a real file hit it.
    """
    import anndata
    import numpy as np
    import pandas as pd

    import tahoe_tool.singlecell_io as writer

    cells = [f"c{i}" for i in range(4)]
    obs = pd.DataFrame(
        {
            "mixed": pd.Series(["a", "b", 3, "d"], index=cells),           # str + number -> object
            "flag": pd.Series([True, False, None, True], index=cells),      # bool + missing -> object
            "clean": pd.Series(["x", "y", "x", "y"], index=cells),          # unaffected, must stay usable
        },
        index=cells,
    )
    assert obs["mixed"].dtype == object and obs["flag"].dtype == object  # the shape under test

    adata = anndata.AnnData(
        X=np.random.default_rng(0).random((4, 3), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
    )
    out = tmp_path / "out"
    writer.write_outputs(adata, str(out), "tool", "model", compute_umap=False)

    written = out / "results.h5ad"
    assert written.is_file()
    back = anndata.read_h5ad(written)
    assert list(back.obs["mixed"].astype(str)) == ["a", "b", "3", "d"]
    assert list(back.obs["flag"].astype(str)) == ["True", "False", "", "True"]
    assert list(back.obs["clean"].astype(str)) == ["x", "y", "x", "y"]
    # The caller's own object is not rewritten: write_outputs works on a copy.
    assert adata.obs["mixed"].dtype == object
