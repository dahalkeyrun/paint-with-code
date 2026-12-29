# data

- `references/<domain>/train` is used by the reward. `heldout` is only for evaluation.
- `curation/<domain>.json` lists the chosen ids. `candidates/` is a download cache and not in git.
- `manifest.csv` holds title, artist, licence and source for every image.

Rebuild oil: `uv run python scripts/fetch_references.py candidates` then `... build`.
Museum search returns wrong images, so a person or agent must **look at every image** before adding its id.

Mithila: `curation/mithila.csv` is the one table of labels, artists, licences, split and crop corners. Edit it, then run
`uv run python scripts/build_mithila.py` (add `--download` on a new machine). It writes the pictures, `manifest.csv` and
`research/images/CREDITS.md`. The user chose on 2026-12-30 to keep the pictures in git. A licence on a photo may not cover the
painting in it, so remove a picture at once if its artist asks.
- Write `unknown` when the source does not name the artist. Never guess a name.
- The same artist or collection (`group`) must not be in both splits; the script refuses.
- `labelled_by` is "AI, by eye". A person who checks a row sets `checked_by_person` to yes.
- Not used: six Janakpur Women's Development Center works on Commons (MAS museum). Their "copyright expired" tags cannot be
  right for living painters. Ask the center for permission first.

Do not: use WikiArt (unknown licence), copy one image into both splits, or generate references with AI.
