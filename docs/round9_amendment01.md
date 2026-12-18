# Round 9 amendment 01 | Remote archive integrity

Applies on publication to main after prelock 2339a44 and before reading any Las Vegas database. Preserve the [original plan](round9_plan.md) and prelock. The only protocol change is how archive integrity is recorded. No change to parent grouping, salt, eligibility, ranking, counts, lock order, systems or decisions.

## Reason and scope

The six ZIP64 objects total about 914 decimal GB. The endpoint supported exact byte ranges and did not supply full-object SHA-256 in the HEAD probes. A full digest would require reading every byte. Before this amendment was published, a metadata feasibility check read archive headers, footers and central directories and compared names with prior inventories. No database was extracted or opened, no outcomes were available and no final split was published. The capacity preview must be reproduced after publication.

## Replacement for the full archive SHA-256 requirement

Use the six objects named in [the metadata inventory](../results/round9_inventory.json) under https://motional-nuplan.s3.amazonaws.com/public/nuplan-v1.1/. Bind exact byte sizes, strong ETags, Last-Modified, SHA-256 of each raw central directory and 98-byte ZIP64 footer, and the sorted basename digest. ETags are opaque validators. Neither these validators nor metadata hashes attest to every byte of the archives.

1. Re-fetch all six directories with tools/round9_inventory.py and reproduce the inventory before the split. Require HTTPS, the registered endpoint, exact 206 ranges and lengths and stable validators. Pin subsequent requests with If-Match. Stop on mismatch, unexpected membership, missing parts, ambiguous city or duplicates. Record the amendment, inventory and tool hashes in the split and final lock.
2. Before the split, reconcile prior training and evaluation manifests. Exclude complete parent drives appearing anywhere in Mini, including reserve. Record all overlaps. Do not infer city novelty solely from disjoint parent IDs. Stop for unresolved prior use.
3. Publish the split before integration extraction. No test extraction before the public final lock. Stream only authorized members in batches. Verify local header identity, compression method, exact byte counts, decompressed size and ZIP CRC32. Compute SHA-256 of each decompressed database before use and record it with its parent, archive, member path, sizes and CRC. Require matching hashes on repeated reads. Report failures and never substitute another drive. CRC32 detects corruption and the first local digest establishes a repeatability reference, without authenticating the source.
4. Keep the test set sealed until the original lock and ancestry checks pass. Publish all exclusions and processing records as specified in the original plan.

## Name-only feasibility audit

Run from the repository root with Python 3.13. The second command expects the 64 Mini basenames and the three original city ZIPs. The directory cache is local. A different inventory aborts without replacing the published preview.

```sh
python tools/round9_inventory.py
python tools/round9_inventory.py --audit E:/nuplan
python -m unittest discover -s tests -p "test_round9*.py"
python -m experiments.round9_prelock check
```

There were 7,577 unique database basenames across 594 inferred parents. Mini matched 34 basenames and 25 parents. Boston, Pittsburgh and Singapore Train matched zero parents. Excluding the Mini parents gives 569 provisional candidates. The original ranking yields the following capacity preview pending provenance checks. Counts are not authorization to open databases.

| Role | Parents | Files | Compressed bytes | Unpacked bytes |
|---|---:|---:|---:|---:|
| Integration | 10 | 164 | 15,607,058,498 | 25,949,372,416 |
| Test | 100 | 1,283 | 153,681,343,958 | 256,025,128,960 |
| Reserve | 459 | unopened | - | - |

Sizes exclude headers, retries, caches and output files. Report results as held-out drives unless upstream city isolation is independently demonstrated.
