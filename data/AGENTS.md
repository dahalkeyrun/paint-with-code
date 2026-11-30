# data

- `references/<domain>/train` is used by the reward. `heldout` is only for evaluation.
- `curation/<domain>.json` lists the chosen ids. `candidates/` is a download cache and not in git.
- `manifest.csv` holds title, artist, licence and source for every image.

Rebuild oil: `uv run python scripts/fetch_references.py candidates` then `... build`.
Museum search returns wrong images, so a person or agent must **look at every image** before adding its id.

Adding Mithila (only after the oil results exist):
1. Use images with a clear licence. A Creative Commons licence on a photo may not cover the painting in it,
   so prefer your own photos taken with the artist's written permission.
2. Put at least 30 JPGs in `references/mithila/train` and 8 different ones in `heldout`.
3. Write `references/mithila/manifest.csv` with the same columns as the oil one.
4. Decide with the user whether the images may be in git. They are ignored by default.
5. Add Mithila test drawings and cheats, pass the scorer checks, then set `"status": "active"` in `domains/mithila.json`.

Do not: use WikiArt (unknown licence), copy one image into both splits, or generate references with AI.
