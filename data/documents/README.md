# Historical sample documents

Only the original performance and OCR calibration studies need these local PDFs.
For notebook 12, ingestion uses the Apple filing and the scanned letter.
The lifecycle test uses the filing and the slides. Notebook 14 used all three
to check false positives in the garbled-text detector.

If you have authorised copies, place these exact files in this directory and
run `shasum -a 256 -c data/documents/SHA256SUMS` from the repository root.
A re-exported PDF or a different edition changes the measurement.
Without the originals, use the saved notebook outputs and the
[performance report](../../docs/performance.md). See the
[provenance notes](../../THIRD_PARTY_NOTICES.md).

| File | Historical ID | Source | Pages |
|---|---|---|---:|
| `ch2.pdf` | D001 | ENSAE Bayesian statistics slides, chapter 2 | 68 |
| `scanned.pdf` | D002 | EPA drinking water sample letter | 3 |
| `apple_10k.pdf` | D003 | Apple Form 10-K for the year ended September 30, 2023 | 74 |

The application and tests run without these files. The [test fixtures](../../tests/fixtures/)
contain original synthetic material. Six sparse slides exercise OCR, page 9
exercises native extraction and retrieval, and the 4∶3 aspect ratio preserves
the image token budget test. The three-page letter has a native heading over
a raster page followed by two image-only pages. Keep these fixtures separate
from research inputs.
