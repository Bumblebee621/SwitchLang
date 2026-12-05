"""
build_v1_blacklist.py — Rebuild the v1 HE corpus with and without BLACKLIST.

v1 is how the HE corpus was first made (commit 7699e29): CulturaX HE read in
order from shard 0, every stripped non-empty line kept, first 5M lines.  One
pass writes both corpora, so they differ only by the blacklisted documents.
OUT_DIR/he_base.txt is the original v1 corpus; OUT_DIR/he_bl.txt is the
shipped data/he_corpus.txt (since 2026-10-17).
OUT_DIR/he_test.txt is the next TEST_LINES non-blacklisted lines after he_bl.txt.

Usage:
    python evaluation/build_v1_blacklist.py OUT_DIR
"""

import os
import random
import sys
from urllib.parse import urlparse

MAX_LINES = 5_000_000
TEST_LINES = 300_000

# Pinned so the same stream comes back every time (dataset last changed 2024-12-16).
CULTURAX_REVISION = '6a8734bc69fefcbb7735f4f9250f43e4cd7a442e'
SEED = 2026
SHARDS_PER_LANG = 6

# Sites never read, subdomains included: mostly religious/rabbinic text whose
# register (Aramaic, archaic Hebrew) is far from what users type, plus sites
# traced from junk corpus lines (naama-carmi.com: blog archive menus).  Picked
# by eye from the top 100 HE sites by word count (a 1/10 sample); the long tail
# was never reviewed, so more sites probably belong here.  On the v1 corpus it
# cost the quadgram a little HE accuracy: FP 237 -> 254, FN 2.77 -> 2.81 per 1k words.
BLACKLIST = frozenset({
    'yeshiva.org.il', 'musaf-shabbat.com', 'mikyab.net', 'laitman.co.il', 'daf-yomi.com',
    'dintora.org', 'hamichlol.org.il', 'en.globes.co.il', 'he.chabad.org', 'chabad.org.il',
    'shabes.net', 'sefaria.org', 'digital-archive.org.il', 'halachabrura.org', 'haoros.com',
    'parshan.co.il', 'ph.yhb.org.il', 'maharitz.co.il', 'torah.etzion.org.il', 'shofar.tv',
    'psika.net', 'naama-carmi.com',
})


def site_of(url):
    """Host of *url* without 'www'/'m' labels, so mobile and desktop count as one site."""
    host = urlparse(url or '').netloc.lower()
    return '.'.join(label for label in host.split('.') if label not in ('www', 'm'))


def blacklisted(site):
    """True if *site* or one of its parent domains is in BLACKLIST."""
    labels = site.split('.')
    return any('.'.join(labels[i:]) in BLACKLIST for i in range(len(labels)))


def shard_files(lang):
    """SHARDS_PER_LANG of *lang*'s parquet files at CULTURAX_REVISION, chosen with SEED."""
    from huggingface_hub import HfApi
    files = sorted(f for f in HfApi().list_repo_files('uonlp/CulturaX', repo_type='dataset',
                                                      revision=CULTURAX_REVISION)
                   if f.startswith(f'{lang}/') and f.endswith('.parquet'))
    return sorted(random.Random(SEED).sample(files, min(SHARDS_PER_LANG, len(files))))


def shard_docs(path):
    """Yield {'text', 'url'} records from one CulturaX parquet file, one row group at a time."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(f'datasets/uonlp/CulturaX@{CULTURAX_REVISION}/{path}') as f:
        for batch in pq.ParquetFile(f, pre_buffer=False).iter_batches(
                batch_size=1000, columns=['text', 'url']):
            yield from batch.to_pylist()


def v1_lines(text):
    return [s for s in (line.strip() for line in (text or '').split('\n')) if s]


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    counts = {'base': 0, 'bl': 0, 'test': 0}
    dropped_docs = 0
    files = {k: open(os.path.join(out_dir, f'he_{k}.txt'), 'w', encoding='utf-8') for k in counts}
    docs = (doc for shard in sorted(shard_files('he')) for doc in shard_docs(shard))
    for doc in docs:
        lines = v1_lines(doc['text'])
        if blacklisted(site_of(doc['url'])):
            dropped_docs += counts['base'] < MAX_LINES
            targets = ['base']
        else:
            # Documents after the blacklisted corpus is full are unseen by both: the test set.
            targets = ['test'] if counts['bl'] >= MAX_LINES else ['base', 'bl']
        for k in targets:
            limit = TEST_LINES if k == 'test' else MAX_LINES
            for line in lines[:limit - counts[k]]:
                files[k].write(line + '\n')
            counts[k] = min(limit, counts[k] + len(lines))
        if counts['test'] >= TEST_LINES:
            break
    for f in files.values():
        f.close()
    print(f'lines: {counts}; blacklisted docs within base: {dropped_docs:,}')


if __name__ == '__main__':
    main()
