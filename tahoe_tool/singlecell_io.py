"""Single-cell input reading and gene mapping, vendored for tamarind-finetune-tahoe-x1.

Source: tamarind-utils run_scripts/singlecell_io.py at 902329d6fde8543587ff656785029af3b68cfbf8 (Tamarind's own
code; imports trimmed to what is used). Lines 32-537 (reading, validation, gene mapping), 544-561 (umap_of, _checked_matrix) and 1070-1195 (input
limits, load_job_input) are verbatim; write_outputs below is the same output contract minus the job-page viewer
store, which a custom tool does not get. The built-in's CLI, read_job, the viewer store and write_training_history
are not carried.

Input problems raise InputError. fail() prints the "TamarindInputError: " marker and exits 2; train.py calls it so a
bad file shows its message instead of a traceback. The predictor lets InputError propagate (the SDK fails the job
with the exception text).
"""
import gzip
import json
import os
import re
import sys
import tempfile
import warnings
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp

MARKER = "TamarindInputError: "

FORMAT_LABELS = {"h5ad": "an AnnData .h5ad file", "10x_h5": "a 10x .h5 matrix", "mtx_zip": "a zipped 10x MTX folder"}
EXTENSION_FORMATS = {".h5ad": "h5ad", ".h5": "10x_h5", ".zip": "mtx_zip"}

# A compressed upload (gzipped MTX in a zip, or an HDF5 file with compressed datasets) can expand
# far past its 5 GB upload size; this caps what one upload may expand to, checked before loading.
MTX_ZIP_MAX_UNCOMPRESSED = 60 * 1024**3
HDF5_MAX_LOGICAL_BYTES = 60 * 1024**3
# Charged per element of a variable-length (string) dataset: a short Python str object plus its pointer.
_VLEN_ITEM_BYTES = 64
MTX_MAX_GENES = 2_000_000
MTX_MAX_CELLS = 50_000_000
# is_integer_counts reads the stored values in chunks of this many, to bound its temporaries.
_COUNTS_CHUNK = 50_000_000
_EXTRACT_CHUNK = 16 * 1024**2
# Above this many cells the UMAP is skipped (it is the slowest step and the viewer subsamples).
UMAP_MAX_CELLS = 1_000_000
UMAP_RANDOM_STATE = 0

PROTEIN_FEATURE_TYPE = "Antibody Capture"
# load_job_input(keep_protein=True) puts the CITE-seq protein counts here, the key totalVI reads.
PROTEIN_OBSM_KEY = "protein_expression"

ENSEMBL_RE = re.compile(r"^ENS([A-Z]*)G\d{6,}(\.\d+)?$")
ENSEMBL_SPECIES = {"": "human", "MUS": "mouse"}


class InputError(Exception):
    """A problem with the customer's file or settings; the message is shown to them."""


def fail(message):
    print(MARKER + str(message), file=sys.stderr, flush=True)
    sys.exit(2)


def _short(exc, limit=300):
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text[:limit]


# ---------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------

def detect_format(path):
    ext = os.path.splitext(path)[1].lower()
    fmt = EXTENSION_FORMATS.get(ext)
    if fmt is None:
        raise InputError(
            f"Unsupported file type {ext or '(none)'}. Upload an .h5ad file, a 10x .h5 matrix, "
            "or a zipped 10x MTX folder (.zip)."
        )
    return fmt


def load(path, fmt=None):
    """Open a count matrix as AnnData (cells x genes)."""
    import anndata

    fmt = fmt or detect_format(path)
    name = os.path.basename(path)
    if fmt in ("h5ad", "10x_h5"):
        check_hdf5_logical_size(path)
    try:
        if fmt == "h5ad":
            adata = anndata.read_h5ad(path)
        elif fmt == "10x_h5":
            import scanpy as sc
            adata = sc.read_10x_h5(path, gex_only=False)
        elif fmt == "mtx_zip":
            adata = _read_mtx_zip(path)
        else:
            raise InputError(f"Unsupported input format {fmt!r}.")
    except InputError:
        raise
    except Exception as exc:  # the readers raise many types for a malformed file
        raise InputError(f"Could not read {name} as {FORMAT_LABELS.get(fmt, fmt)}: {_short(exc)}")
    adata.obs_names = adata.obs_names.astype(str)
    adata.var_names = adata.var_names.astype(str)
    if adata.n_obs == 0:
        raise InputError(f"{name} has no cells.")
    if adata.n_vars == 0:
        raise InputError(f"{name} has no genes.")
    if not adata.obs_names.is_unique:
        adata.obs_names_make_unique()
    return adata


def check_hdf5_logical_size(path, limit=None):
    """Refuse an HDF5 file whose datasets expand past the cap, reading only their shapes.

    HDF5 compression means the on-disk size says nothing about what loading allocates, so sum
    every dataset's uncompressed size (elements x item size) before anndata reads any of it.
    """
    import h5py

    limit = HDF5_MAX_LOGICAL_BYTES if limit is None else limit
    total = [0]

    def visit(_, obj):
        if isinstance(obj, h5py.Dataset):
            # Variable-length strings (obs/var/uns text) become Python objects when read; their
            # on-disk size says nothing (an unallocated chunked dataset is near-empty), so charge
            # each element a conservative per-object cost instead of skipping them.
            per_item = _VLEN_ITEM_BYTES if obj.dtype.kind == "O" else int(obj.dtype.itemsize)
            total[0] += int(obj.size) * per_item

    try:
        with h5py.File(path, "r") as fh:
            fh.visititems(visit)
    except OSError as exc:
        raise InputError(f"Could not read {os.path.basename(path)} as an HDF5 file: {_short(exc)}")
    if total[0] > limit:
        raise InputError(
            f"The file expands to about {total[0] / 1024**3:.0f} GB when loaded, over the "
            f"{limit / 1024**3:.0f} GB limit. Subset the cells or drop unneeded layers and upload it again."
        )
    return total[0]


def _zip_member(names, stem):
    """The one member whose basename is <stem> or <stem>.gz, at any folder depth."""
    hits = [n for n in names if os.path.basename(n) in (stem, stem + ".gz")]
    hits = [n for n in hits if not os.path.basename(n).startswith("._")]  # macOS resource forks
    if len(hits) > 1:
        raise InputError(f"The zip holds more than one {stem}; zip a single 10x MTX folder.")
    return hits[0] if hits else None


def _extract_member(zf, member, dest_dir, budget):
    """Stream one member (gunzipping a .gz) to a file on disk, charging its expanded size to budget.

    ZipInfo.file_size is the size of the inner .gz, not of what it expands to, so the cap has to be
    enforced while decompressing; streaming also keeps a large matrix out of memory until mmread.
    """
    out_path = os.path.join(dest_dir, os.path.basename(member).removesuffix(".gz"))
    with zf.open(member) as raw, open(out_path, "wb") as out:
        source = gzip.GzipFile(fileobj=raw) if member.endswith(".gz") else raw
        while True:
            chunk = source.read(_EXTRACT_CHUNK)
            if not chunk:
                break
            budget[0] -= len(chunk)
            if budget[0] < 0:
                raise InputError("The zip expands to more than 60 GB; upload an .h5ad instead.")
            out.write(chunk)
    return out_path


MTX_HEADER_MAX_BYTES = 1024 * 1024


def _mtx_size_line(fh, check_banner=False):
    """The size line of a Matrix Market stream, reading at most MTX_HEADER_MAX_BYTES of header.

    readline() with a limit: a crafted file (or a gzip member that expands) can hold one enormous
    comment line, which an unbounded readline would expand into memory whole.
    """
    budget = MTX_HEADER_MAX_BYTES
    first = True
    while True:
        line = fh.readline(budget + 1)
        budget -= len(line)
        if budget < 0:
            raise InputError("matrix.mtx has a header longer than 1 MB; it is not a valid Matrix Market file.")
        if first and check_banner and not line.startswith(b"%%MatrixMarket"):
            raise InputError("matrix.mtx is not a Matrix Market file.")
        first = False
        if not line.startswith(b"%"):
            return line


def check_mtx_dimensions(path):
    """Refuse a Matrix Market header whose declared size would not fit, before mmread allocates it.

    The expanded-byte cap does not cover this: a tiny file can declare 10^12 rows, and the CSR
    conversion sizes its index arrays from the header, not from the entries actually present.
    """
    with open(path, "rb") as fh:
        line = _mtx_size_line(fh, check_banner=True)
    try:
        rows, cols, entries = (int(x) for x in line.split()[:3])
    except ValueError:
        raise InputError("matrix.mtx has no valid size line (genes cells entries).")
    if min(rows, cols, entries) < 0 or rows > MTX_MAX_GENES or cols > MTX_MAX_CELLS:
        raise InputError(
            f"matrix.mtx declares {rows} genes x {cols} cells; the limit is {MTX_MAX_GENES:,} genes "
            f"and {MTX_MAX_CELLS:,} cells."
        )
    # COO row/col (int64 each) + value (float64) per entry, as mmread holds them.
    if entries * 24 > MTX_ZIP_MAX_UNCOMPRESSED:
        raise InputError(f"matrix.mtx declares {entries:,} entries, more than this tool can load.")
    return rows, cols, entries


def _read_mtx_zip(path):
    import anndata
    import scipy.io

    with zipfile.ZipFile(path) as zf, tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(path))) as tmp:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        matrix = _zip_member(names, "matrix.mtx")
        barcodes = _zip_member(names, "barcodes.tsv")
        features = _zip_member(names, "features.tsv") or _zip_member(names, "genes.tsv")
        missing = [label for label, m in (("matrix.mtx", matrix), ("barcodes.tsv", barcodes),
                                          ("features.tsv or genes.tsv", features)) if m is None]
        if missing:
            raise InputError("The zip is missing " + ", ".join(missing) + " (gzipped or not).")
        budget = [MTX_ZIP_MAX_UNCOMPRESSED]
        try:
            paths = [_extract_member(zf, m, tmp, budget) for m in (matrix, barcodes, features)]
        except (OSError, EOFError, zipfile.BadZipFile) as exc:  # a corrupt .gz or zip member
            raise InputError(f"Could not unpack the zip: {_short(exc)}")
        check_mtx_dimensions(paths[0])
        mat = scipy.io.mmread(paths[0])
        cells = pd.read_csv(paths[1], sep="\t", header=None, dtype=str)
        feats = pd.read_csv(paths[2], sep="\t", header=None, dtype=str)
    mat = sp.csr_matrix(mat).T.tocsr()  # 10x stores genes x cells
    if mat.shape != (len(cells), len(feats)):
        raise InputError(
            f"matrix.mtx is {mat.shape[1]} genes x {mat.shape[0]} cells, but there are "
            f"{len(feats)} features and {len(cells)} barcodes."
        )
    var = pd.DataFrame(index=pd.Index(feats[0].astype(str).values))
    if feats.shape[1] > 1:
        var["gene_symbols"] = feats[1].astype(str).values
    if feats.shape[1] > 2:
        var["feature_types"] = feats[2].astype(str).values
    obs = pd.DataFrame(index=pd.Index(cells[0].astype(str).values))
    # Duplicate feature IDs are kept as they are: making them unique would rename the repeats
    # (ID-1, ...) out of every vocabulary, while map_genes sums them into one gene.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adata = anndata.AnnData(X=mat, obs=obs, var=var)
    return adata


def keep_feature_type(adata, feature_type="Gene Expression"):
    """Drop antibody-capture/CRISPR features from a multi-modal 10x matrix; RNA models read genes only."""
    if "feature_types" not in adata.var.columns:
        return adata
    mask = (adata.var["feature_types"].astype(str) == feature_type).values
    if not mask.any():
        raise InputError(f"The matrix has no '{feature_type}' features.")
    return adata if mask.all() else adata[:, mask].copy()


def protein_counts_mask(adata, feature_type=PROTEIN_FEATURE_TYPE):
    """Boolean mask of the antibody-capture features, or None when there are none."""
    if "feature_types" not in adata.var.columns:
        return None
    mask = (adata.var["feature_types"].astype(str) == feature_type).values
    return mask if mask.any() else None


def protein_counts(adata, feature_type=PROTEIN_FEATURE_TYPE):
    """The CITE-seq antibody-capture counts as a cells x proteins DataFrame, or None when there are none."""
    mask = protein_counts_mask(adata, feature_type)
    if mask is None:
        return None
    matrix = adata.X[:, mask]
    check_finite_nonnegative(matrix, "The antibody-capture (protein) counts")
    if not is_integer_counts(matrix):
        raise InputError("The antibody-capture (protein) features do not hold raw integer counts.")
    dense = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    names = pd.Index(adata.var_names[mask].astype(str))
    unnamed = names.str.strip().str.lower().isin(["", "nan", "none"])
    if unnamed.any():
        # A blank ID reads back as "nan"; it would align with any other unnamed protein.
        raise InputError(f"{int(unnamed.sum())} antibody-capture (protein) features have no name. Name every protein.")
    if not names.is_unique:
        # Suffixing (CD3, CD3-1) would not mean the same protein in a reference and a query.
        repeated = ", ".join(map(str, pd.unique(names[names.duplicated()])[:10]))
        raise InputError(f"Each antibody-capture (protein) feature needs its own name; repeated: {repeated}.")
    return pd.DataFrame(dense.astype(np.float32), index=adata.obs_names, columns=names)


# ---------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------

def _values(matrix):
    """The stored values of a dense or sparse matrix, as a flat array (no densifying)."""
    if sp.issparse(matrix):
        return np.asarray(matrix.data)
    return np.asarray(matrix).ravel()


def is_integer_counts(matrix):
    """True when every stored nonzero value is a finite, non-negative whole number (and there is one).

    Every value is checked, in chunks: a sampled check would accept a matrix whose few fractional
    values fall between the sample positions, and a model would then read them as counts.
    """
    values = _values(matrix)
    seen = False
    for start in range(0, values.size, _COUNTS_CHUNK):
        chunk = values[start:start + _COUNTS_CHUNK]
        chunk = chunk[chunk != 0]
        if chunk.size == 0:
            continue
        seen = True
        if not (np.all(np.isfinite(chunk)) and chunk.min() >= 0 and np.all(np.mod(chunk, 1) == 0)):
            return False
    return seen


def check_finite_nonnegative(matrix, where):
    values = _values(matrix)
    if values.size and not np.all(np.isfinite(values)):
        raise InputError(f"{where} contains NaN or infinite values.")
    if values.size and values.min() < 0:
        raise InputError(f"{where} contains negative values; models read raw or normalized expression, not scaled data.")


def use_raw_counts(adata, counts_layer=None):
    """Return a copy whose X holds raw integer counts, read from the named layer, X, or .raw.

    Most single-cell models (and scVI) need raw counts, and a processed .h5ad usually keeps them
    in layers["counts"] or .raw with log-normalized values in X, so look there before refusing.
    """
    import anndata

    if counts_layer:
        if counts_layer not in adata.layers:
            available = ", ".join([str(k) for k in adata.layers.keys() if k is not None][:20]) or "none"
            raise InputError(f"Layer '{counts_layer}' is not in the file. Layers: {available}.")
        source = adata.layers[counts_layer]
        where = f"layer '{counts_layer}'"
        if not is_integer_counts(source):
            raise InputError(f"Layer '{counts_layer}' does not hold raw integer counts.")
        out = adata.copy()
        out.X = source.copy()
    elif adata.X is not None and is_integer_counts(adata.X):
        out, where = adata.copy(), "X"
    elif "counts" in adata.layers and is_integer_counts(adata.layers["counts"]):
        out, where = adata.copy(), "layer 'counts'"
        out.X = adata.layers["counts"].copy()
    elif adata.raw is not None and is_integer_counts(adata.raw.X):
        where = ".raw"
        out = anndata.AnnData(X=adata.raw.X.copy(), obs=adata.obs.copy(), var=adata.raw.var.copy(),
                              obsm=dict(adata.obsm), uns=dict(adata.uns))
    else:
        raise InputError(
            "This model needs raw integer counts, but X looks normalized and there is no counts "
            "layer or .raw with counts. Upload the unnormalized matrix, or name the layer that "
            "holds the counts."
        )
    check_finite_nonnegative(out.X, f"The counts in {where}")
    out.X = sp.csr_matrix(out.X, dtype=np.float32)
    out.uns["tamarind_counts_source"] = where
    return out


def check_obs_column(adata, column, role="label", min_classes=None, min_per_class=None):
    """The named per-cell column, checked for a role ("label", "batch", "condition")."""
    if column not in adata.obs.columns:
        available = ", ".join(map(str, list(adata.obs.columns)[:30])) or "none"
        raise InputError(f"The {role} column '{column}' is not in the cell metadata (obs). Columns: {available}.")
    values = adata.obs[column]
    present = values.dropna().astype(str)
    present = present[present.str.strip() != ""]
    if present.empty:
        raise InputError(f"The {role} column '{column}' is empty.")
    if min_classes or min_per_class:
        counts = present.value_counts()
        if min_classes and len(counts) < min_classes:
            raise InputError(f"The {role} column '{column}' needs at least {min_classes} distinct values; it has {len(counts)}.")
        if min_per_class:
            small = counts[counts < min_per_class]
            if len(small):
                listed = ", ".join(f"{k} ({v})" for k, v in small.head(10).items())
                raise InputError(
                    f"Every {role} needs at least {min_per_class} cells. Too few: {listed}. "
                    "Merge or remove those classes."
                )
    return values


# ---------------------------------------------------------------------------------------------
# Genes
# ---------------------------------------------------------------------------------------------

def strip_version(gene_id):
    return gene_id.split(".", 1)[0] if ENSEMBL_RE.match(gene_id) else gene_id


def input_gene_ids(adata, gene_column=None):
    """The genes as strings: var_names, or a var column the customer named."""
    if gene_column:
        if gene_column not in adata.var.columns:
            available = ", ".join(map(str, list(adata.var.columns)[:30])) or "none"
            raise InputError(f"The gene column '{gene_column}' is not in the gene metadata (var). Columns: {available}.")
        return pd.Index(adata.var[gene_column].astype(str).values)
    return pd.Index(adata.var_names.astype(str))


def classify_gene_ids(ids):
    """{"kind": "ensembl" | "symbol", "species": "human" | "mouse" | None, "ensembl_fraction": float}."""
    ids = pd.Index(ids).astype(str)
    matches = ids.str.match(ENSEMBL_RE.pattern)
    fraction = float(matches.mean()) if len(ids) else 0.0
    species = None
    if fraction >= 0.5:
        prefixes = ids[matches].str.extract(r"^ENS([A-Z]*)G", expand=False).value_counts()
        species = ENSEMBL_SPECIES.get(prefixes.index[0]) if len(prefixes) else None
    return {"kind": "ensembl" if fraction >= 0.5 else "symbol", "species": species, "ensembl_fraction": fraction}


def map_genes(adata, vocab, target="ensembl", gene_column=None, min_genes=500, species=None, aliases=None):
    """Restrict and rename genes to a model's vocabulary, summing counts of genes that collapse together.

    vocab: DataFrame with an `ensembl_id` column, and a `symbol` column when the model's genes can
    be named by symbol (needed to translate between the two). target: which of the two the model
    reads. aliases: optional {name: ensembl_id} the model ships for names its vocabulary does not
    hold directly (retired Ensembl IDs, symbol synonyms); consulted, case-insensitively, only for
    genes the vocabulary missed. Returns (mapped AnnData with var_names in the target namespace,
    stats dict).
    """
    ids = input_gene_ids(adata, gene_column)
    info = classify_gene_ids(ids)
    if species and info["species"] and info["species"] != species:
        raise InputError(f"The genes look like {info['species']} Ensembl IDs, but this model reads {species} genes.")

    vocab = vocab.dropna(subset=["ensembl_id"]).copy()
    vocab["ensembl_id"] = vocab["ensembl_id"].astype(str).map(strip_version)
    if info["kind"] == "ensembl":
        keys = ids.map(strip_version)
        lookup = dict(zip(vocab["ensembl_id"], vocab["ensembl_id"]))
    else:
        if "symbol" not in vocab.columns:
            raise InputError(
                "This model needs Ensembl gene IDs (like ENSG00000141510), and the genes in the file "
                "look like symbols. Name the gene-metadata column that holds Ensembl IDs."
            )
        keys = ids
        sym = vocab.dropna(subset=["symbol"]).drop_duplicates("symbol")
        lookup = dict(zip(sym["symbol"].astype(str), sym["ensembl_id"]))
        # Exact first, then case-insensitive for keys the exact pass missed.
        upper = {k.upper(): v for k, v in lookup.items()}
        lookup = {**{k: upper[k.upper()] for k in keys if k not in lookup and k.upper() in upper}, **lookup}
    aliased = 0
    if aliases:
        known = set(vocab["ensembl_id"])
        by_upper = {str(k).upper(): strip_version(str(v)) for k, v in aliases.items() if v is not None}
        extra = {k: by_upper[k.upper()] for k in keys if k not in lookup and by_upper.get(k.upper()) in known}
        aliased = len(extra)
        lookup = {**extra, **lookup}
    if target == "symbol":
        if "symbol" not in vocab.columns:
            raise ValueError("vocab needs a symbol column for target='symbol'")
        to_symbol = dict(zip(vocab["ensembl_id"], vocab["symbol"].astype(str)))
        lookup = {k: to_symbol[v] for k, v in lookup.items() if v in to_symbol}
    elif target != "ensembl":
        raise ValueError(f"unknown target {target!r}")

    mapped = np.array([lookup.get(k) for k in keys], dtype=object)
    keep = np.flatnonzero(pd.notna(mapped))
    targets = pd.Index(mapped[keep].astype(str))
    out_genes = pd.Index(pd.unique(targets))
    # Counted after collapsing: 500 columns that all name one gene are one gene, not 500.
    if len(out_genes) < min_genes:
        kind = "Ensembl IDs" if info["kind"] == "ensembl" else "gene symbols"
        raise InputError(
            f"Only {len(out_genes)} distinct genes in the file are in this model's vocabulary "
            f"(it needs at least {min_genes}; the file has {len(ids)} gene columns). The genes were read as {kind}"
            + (f" from column '{gene_column}'" if gene_column else " from the gene names")
            + "; if another gene-metadata column holds Ensembl IDs or symbols, name it."
        )
    # A sparse indicator (input gene -> output gene) folds duplicates into one summed column.
    indicator = sp.csr_matrix(
        (np.ones(len(keep), dtype=np.float32), (keep, out_genes.get_indexer(targets))),
        shape=(adata.n_vars, len(out_genes)),
    )
    X = sp.csr_matrix(adata.X) @ indicator
    import anndata
    out = anndata.AnnData(X=sp.csr_matrix(X, dtype=np.float32), obs=adata.obs.copy(),
                          var=pd.DataFrame(index=out_genes), uns=dict(adata.uns))
    stats = {
        "gene_id_kind": info["kind"],
        "gene_id_species": info["species"],
        "genes_in_input": int(adata.n_vars),
        "genes_used": int(len(out_genes)),
        "genes_merged": int(len(keep) - len(out_genes)),
        "genes_via_alias": int(aliased),
        "gene_overlap": round(len(out_genes) / max(len(vocab), 1), 4),
    }
    return out, stats


# ---------------------------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------------------------

def umap_of(embedding, random_state=UMAP_RANDOM_STATE):
    import anndata
    import scanpy as sc

    holder = anndata.AnnData(X=sp.csr_matrix((embedding.shape[0], 1), dtype=np.float32))
    holder.obsm["X_emb"] = embedding
    sc.pp.neighbors(holder, use_rep="X_emb", random_state=random_state)
    sc.tl.umap(holder, random_state=random_state)
    return np.asarray(holder.obsm["X_umap"], dtype=np.float32)


def _checked_matrix(matrix, n_obs, what):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape[0] != n_obs:
        raise ValueError(f"{what} has {matrix.shape[0]} rows for {n_obs} cells")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{what} has NaN or infinite values")
    return matrix



def coerce_object_columns(adata):
    """Make `adata.obs`/`adata.var` writable as h5ad whatever pandas version the image resolved.

    With pandas 3, anndata refuses an object-dtype column: `TypeError: Can't implicitly convert non-string
    objects to strings`. It is the USER's own cell metadata that trips it -- a mixed string/number annotation,
    or booleans with a missing value -- and it raises in write_h5ad, after every bit of compute, so the run
    is lost at the last step. Pure strings are unaffected (pandas 3 gives them the new `str` dtype), which is
    why clean fixtures never caught it. Each offending column becomes a categorical of strings, missing values
    the empty string, which every anndata version writes and reads back.
    """
    for frame in (adata.obs, adata.var):
        for name in list(frame.columns):
            if frame[name].dtype == object:
                column = frame[name]
                frame[name] = pd.Categorical(column.astype(str).where(column.notna(), ""))
    return adata

def write_outputs(adata, out_dir, tool, model, embedding=None, labels=None, label_scores=None,
                  extra_summary=None, compute_umap=True, umap_basis=None):
    """Write the shared contract. `adata` is the cells as uploaded (all genes), in model row order.

    Same as the built-in's write_outputs (lines 564-642 at the pin) except: the job-page viewer store
    (write_viewer_stores) is not written, and the per-cell table is returned as well as written to cells.csv, so
    the predictor can return it as rows.

    umap_basis: for a tool with no embedding of its own (a classifier), the matrix to lay the UMAP
    out from, usually a PCA of the normalized expression. It is kept as obsm["X_pca"] and is not
    written to embeddings.npy, which stays reserved for a model's own embedding.

    Returns (summary dict, per-cell DataFrame).
    """
    os.makedirs(out_dir, exist_ok=True)
    result = adata.copy()
    key = re.sub(r"[^A-Za-z0-9_]+", "_", model).strip("_").lower() or tool
    summary = {"tool": tool, "model": model, "cells": int(result.n_obs), "genes_in_file": int(result.n_vars)}
    table = pd.DataFrame({"cell_id": result.obs_names.astype(str)})

    basis = None
    if embedding is not None:
        embedding = _checked_matrix(embedding, result.n_obs, "embedding")
        result.obsm[f"X_{key}"] = embedding
        np.save(os.path.join(out_dir, "embeddings.npy"), embedding)
        summary["embedding_key"] = f"X_{key}"
        summary["embedding_dims"] = int(embedding.shape[1])
        basis = embedding
    elif umap_basis is not None:
        basis = _checked_matrix(umap_basis, result.n_obs, "umap_basis")
        result.obsm["X_pca"] = basis
        summary["umap_basis"] = "X_pca"
    if basis is not None:
        if compute_umap and 15 < result.n_obs <= UMAP_MAX_CELLS:
            coords = umap_of(basis)
            result.obsm["X_umap"] = coords
            table["umap_1"], table["umap_2"] = coords[:, 0], coords[:, 1]
            summary["umap"] = True
        else:
            summary["umap"] = False
    elif "X_umap" in result.obsm:
        # A layout the caller kept from the file (no basis to lay one out from): it still goes in
        # cells.csv, like a computed one.
        coords = np.asarray(result.obsm["X_umap"])
        if coords.ndim == 2 and coords.shape[0] == result.n_obs and coords.shape[1] >= 2:
            table["umap_1"], table["umap_2"] = coords[:, 0], coords[:, 1]

    if labels is not None:
        labels = pd.Series(list(labels), index=result.obs_names) if len(labels) == result.n_obs else None
        if labels is None:
            raise ValueError("labels must have one entry per cell")
        if labels.isna().any():
            raise ValueError("labels has missing predictions; a cell with no label must not be published as 'nan'")
        labels = labels.astype(str)
        result.obs[f"{key}_label"] = pd.Categorical(labels.values)
        table[f"{key}_label"] = labels.values
        summary["label_column"] = f"{key}_label"
        summary["label_counts"] = {str(k): int(v) for k, v in labels.value_counts().head(200).items()}
        if label_scores is not None:
            scores = np.asarray(label_scores, dtype=np.float32).ravel()
            if scores.shape[0] != result.n_obs:
                raise ValueError(f"label_scores has {scores.shape[0]} values for {result.n_obs} cells")
            if not np.all(np.isfinite(scores)) or scores.min() < 0 or scores.max() > 1:
                raise ValueError("label_scores must be finite and within [0, 1]")
            result.obs[f"{key}_label_score"] = scores
            table[f"{key}_label_score"] = scores

    if extra_summary:
        summary.update(extra_summary)
    kept = summary.get("label_column")
    if labels is None and kept in result.obs.columns and kept not in table.columns:
        # A label the caller took from the file's own cell table (no predictions): cells.csv
        # carries it like a predicted one.
        values = result.obs[kept]
        table[kept] = values.astype(object).where(values.notna(), "").astype(str).values
    coerce_object_columns(result)
    result.write_h5ad(os.path.join(out_dir, "results.h5ad"), compression="gzip")
    table.to_csv(os.path.join(out_dir, "cells.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return summary, table


# ---------------------------------------------------------------------------------------------
# Job input
# ---------------------------------------------------------------------------------------------

def count_cells(path, fmt=None):
    """The file's cell count from its headers alone (no matrix read), or None when it cannot tell.

    For a tool whose memory sizing caps the cells it takes: the cap has to be checked before
    load() materializes the matrix, or an oversized upload OOMs instead of being refused.
    """
    import h5py

    fmt = fmt or detect_format(path)
    try:
        if fmt == "h5ad":
            with h5py.File(path, "r") as fh:
                x = fh.get("X")
                if isinstance(x, h5py.Dataset):
                    return int(x.shape[0])
                if x is not None and "shape" in x.attrs:
                    return int(x.attrs["shape"][0])
                obs = fh.get("obs")
                index = obs.attrs.get("_index") if obs is not None else None
                return int(obs[index].shape[0]) if index is not None and index in obs else None
        if fmt == "10x_h5":
            with h5py.File(path, "r") as fh:
                group = fh["matrix"] if "matrix" in fh else next(iter(fh.values()))
                return int(group["shape"][1])  # features x barcodes
        if fmt == "mtx_zip":
            header = mtx_zip_header(path)
            return header[1] if header else None  # genes x cells
    except (OSError, KeyError, ValueError, IndexError, StopIteration):
        return None
    return None


def mtx_zip_header(path):
    """(genes, cells, entries) from the size line of a zipped matrix.mtx, or None when unreadable."""
    try:
        with zipfile.ZipFile(path) as zf:
            member = _zip_member([i.filename for i in zf.infolist() if not i.is_dir()], "matrix.mtx")
            if member is None:
                return None
            with zf.open(member) as raw:
                fh = gzip.GzipFile(fileobj=raw) if member.endswith(".gz") else raw
                line = _mtx_size_line(fh)
                rows, cols, entries = (int(x) for x in line.split()[:3])
                return rows, cols, entries
    except (OSError, ValueError, zipfile.BadZipFile, InputError):
        return None


def check_input_limits(job, max_cells=None, max_bytes=None):
    """A tool's own caps, checked from the file's headers before anything is loaded: the cell count,
    and an HDF5 file's uncompressed dataset size (a zipped MTX's declared entries)."""
    fmt = job.get("input_format") or detect_format(job["input_path"])
    if max_cells is not None:
        cells = count_cells(job["input_path"], fmt)
        if cells is not None and cells > max_cells:
            raise InputError(f"The file has {cells:,} cells; this tool takes at most {max_cells:,} per job.")
    if max_bytes is not None and fmt in ("h5ad", "10x_h5"):
        check_hdf5_logical_size(job["input_path"], limit=max_bytes)
    if max_bytes is not None and fmt == "mtx_zip":
        header = mtx_zip_header(job["input_path"])
        # COO row/col (int64 each) + value (float64) per entry, as mmread holds them.
        if header and header[2] * 24 > max_bytes:
            raise InputError(
                f"matrix.mtx declares {header[2]:,} entries, about {header[2] * 24 / 1024**3:.0f} GB when "
                f"loaded, over this tool's {max_bytes / 1024**3:.0f} GB limit. Subset the cells and upload it again."
            )


def load_job_input(job, need_counts=True, gene_expression_only=True, max_cells=None, max_bytes=None,
                   keep_protein=False):
    """Open the staged file and apply the job's counts-layer choice. Returns (original, working).

    max_cells / max_bytes: a tool's own caps, below the shared ones, for what its pod can hold:
    the cell count from the file's headers, and an HDF5 file's uncompressed dataset size. Both are
    checked before anything is loaded.

    keep_protein: when the matrix also holds antibody-capture features (CITE-seq), keep their
    counts in working.obsm[PROTEIN_OBSM_KEY] after the RNA-only filter drops them.
    """
    check_input_limits(job, max_cells=max_cells, max_bytes=max_bytes)
    original = load(job["input_path"], job.get("input_format"))
    has_protein = keep_protein and protein_counts_mask(original) is not None
    if keep_protein and need_counts:
        # Resolve raw counts on every feature first, so the proteins come from the same source
        # (named layer, X, layers["counts"] or .raw) as the genes.
        full = use_raw_counts(original, job.get("counts_layer"))
        # .raw often keeps only feature names, and may hold more genes than var: carry var's
        # columns (feature_types, a chosen gene column, ...) over by feature name. A feature var
        # does not know (a gene filtered out of var) reads as RNA, with no other metadata.
        known_var = original.var[~original.var.index.duplicated()]
        for column in known_var.columns:
            if column not in full.var.columns:
                values = known_var[column].reindex(full.var_names)
                if column == "feature_types":
                    values = values.astype(object).fillna("Gene Expression")
                full.var[column] = values.values
        working = keep_feature_type(full) if gene_expression_only else full
        # Detected in the resolved source too: a processed file can keep the proteins only in .raw.
        proteins = protein_counts(full)
        if proteins is None and has_protein:
            raise InputError(
                f"The file has antibody-capture (protein) features, but the raw counts were found in "
                f"{full.uns.get('tamarind_counts_source', 'another source')}, which holds no protein counts. "
                "Upload a file whose raw counts include the proteins, or name the layer that holds both.")
        working = working.copy() if working is full else working
        # Only a panel protein_counts validated may sit under this key: a processed file can carry
        # its own obsm["protein_expression"] (normalized, or an unnamed array).
        working.obsm.pop(PROTEIN_OBSM_KEY, None)
        if proteins is not None:
            working.obsm[PROTEIN_OBSM_KEY] = proteins
    else:
        proteins = protein_counts(original) if has_protein else None
        working = keep_feature_type(original) if gene_expression_only else original
        if proteins is not None:
            working = working.copy() if working is original else working
            working.obsm[PROTEIN_OBSM_KEY] = proteins
        if need_counts:
            working = use_raw_counts(working, job.get("counts_layer"))
        else:
            check_finite_nonnegative(working.X, "X")
    for role in ("label", "batch", "condition"):
        column = job.get(f"{role}_column")
        if column:
            check_obs_column(working, column, role)
    return original, working

