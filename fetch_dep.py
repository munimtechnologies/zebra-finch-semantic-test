#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# MV2, Munim, Inc. Made with AI agents working in MV2's name.
"""Fetch the stage-1 module zf_semantic.py from MV2's public repo and pin it by its git
blob SHA-1, so stage ZF2 runs exactly the code that produced the graded stage-1 result.
Writes it next to this file, or to /tmp/zfdep if that folder is not writable."""

import hashlib
import os
import sys
import urllib.request

URL = ("https://raw.githubusercontent.com/munimtechnologies/zebra-finch-semantic-test/"
       "main/zf_semantic.py")
BLOB_SHA1 = "acaf3f95a6e9fb91e6a5f78d9cb84ba977c40df4"
UA = {"User-Agent": "mv2-research-job/1.0 (open research; Apache-2.0)"}


def git_blob_sha1(data):
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def main():
    req = urllib.request.Request(URL, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    got = git_blob_sha1(data)
    if got != BLOB_SHA1:
        print("PIN MISMATCH", got, "expected", BLOB_SHA1)
        return 1
    for d in (os.path.dirname(os.path.abspath(__file__)), "/tmp/zfdep"):
        try:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "zf_semantic.py"), "wb") as fh:
                fh.write(data)
            print("zf_semantic.py pinned", got, "->", d)
            return 0
        except OSError as e:
            print("cannot write to", d, repr(e)[:200])
    return 1


if __name__ == "__main__":
    sys.exit(main())
