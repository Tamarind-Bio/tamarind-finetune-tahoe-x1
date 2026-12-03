"""Build-time only: download the Tahoe-x1 checkpoints, verify every file, and build the gene-symbol table.

Run by the Dockerfile (the runtime has no network):  python bake_weights.py /opt/tahoe-x1 --sizes 70m,1b

Checkpoints: huggingface.co/tahoebio/Tahoe-x1 at the commit in weights_manifest.json; every file is checked for size and
sha256. They land in <dest>/weights/<size>-model/{model.safetensors, vocab.json, model_config.yml, collator_config.yml}.
Gene symbols: <dest>/gene_symbols.tsv (ensembl_id, symbol) for the vocabulary's Ensembl IDs, from GENCODE v44 gene names with
HGNC approved symbols filling IDs GENCODE leaves unnamed, exactly as the built-in image's make_gene_symbols.py does.
Standard library only.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GENCODE_URL = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/gencode.v44.basic.annotation.gtf.gz"
GENCODE_SHA256 = "3e52f82c63f8fd860bf632ccde10441c05751f4c342ad08c0a98e9e2700171a5"
HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/hgnc_complete_set_2026-10-06.txt"
HGNC_SHA256 = "8bf6f686e640dbc864a346484626953621b0500d900d26cd085a35c2782d725d"
GENE_SYMBOLS_SHA256 = {"70m,1b": "e85317592f01df0a86b3bdd2d90e028c911d1c1ef82fbf9d2c455a0fdfce3e46"}


def fetch(url, dest, sha256, size=None):
    digest = hashlib.sha256()
    total = 0
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=300) as response, open(tmp, "wb") as out:
        while True:
            chunk = response.read(1 << 22)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
            out.write(chunk)
    if (size is not None and total != size) or digest.hexdigest() != sha256:
        os.remove(tmp)
        raise SystemExit(f"{url}: got {total} bytes sha256 {digest.hexdigest()}, expected {size} bytes sha256 {sha256}")
    os.replace(tmp, dest)
    print(f"ok {dest} ({total} bytes)", flush=True)


def gene_symbols(vocab_paths, gtf_path, hgnc_path):
    """The built-in image's make_gene_symbols.py, verbatim logic (ids: ENSG ids of the vocabularies given)."""
    ids = set()
    for path in vocab_paths:
        ids |= {k for k in json.load(open(path)) if k.startswith("ENSG")}
    names = {}
    with gzip.open(gtf_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.split("\t", 9)
            if cols[2] != "gene":
                continue
            gene_id = re.search(r'gene_id "([^"]+)"', cols[8]).group(1).split(".")[0]
            gene_name = re.search(r'gene_name "([^"]+)"', cols[8]).group(1)
            if gene_id in ids and gene_name != gene_id:
                names.setdefault(gene_id, gene_name)
    with open(hgnc_path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gene_id = row.get("ensembl_gene_id") or ""
            if gene_id in ids and gene_id not in names and row.get("symbol"):
                names[gene_id] = row["symbol"]
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["ensembl_id", "symbol"])
    for gene_id in sorted(names):
        writer.writerow([gene_id, names[gene_id]])
    return out.getvalue(), len(names), len(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dest")
    parser.add_argument("--sizes", default="70m,1b")
    args = parser.parse_args()
    with open(os.path.join(HERE, "weights_manifest.json")) as fh:
        manifest = json.load(fh)
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    vocabs = []
    for size in sizes:
        folder = os.path.join(args.dest, "weights", f"{size}-model")
        os.makedirs(folder, exist_ok=True)
        for filename, info in manifest["sizes"][size].items():
            url = f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/{size}-model/{filename}"
            fetch(url, os.path.join(folder, filename), info["sha256"], info["size"])
        vocabs.append(os.path.join(folder, "vocab.json"))
    work = os.path.join(args.dest, "_gene_sources")
    os.makedirs(work, exist_ok=True)
    gtf, hgnc = os.path.join(work, "gencode.gtf.gz"), os.path.join(work, "hgnc.txt")
    fetch(GENCODE_URL, gtf, GENCODE_SHA256)
    fetch(HGNC_URL, hgnc, HGNC_SHA256)
    text, named, total = gene_symbols(vocabs, gtf, hgnc)
    expected = GENE_SYMBOLS_SHA256.get(",".join(sizes))
    if expected and hashlib.sha256(text.encode()).hexdigest() != expected:
        raise SystemExit("gene_symbols.tsv does not match the pinned sha256")
    with open(os.path.join(args.dest, "gene_symbols.tsv"), "w", newline="") as fh:
        fh.write(text)
    for leftover in (gtf, hgnc):
        os.remove(leftover)
    os.rmdir(work)
    print(f"ok gene_symbols.tsv ({named} of {total} vocabulary genes named)", flush=True)


if __name__ == "__main__":
    main()
