# Encoder sanity check: zero-shot day vs night

Encoder `ViT-B-32-quickgelu` / `openai`, embeddings as shipped in `data/embeddings/`.

- night prompt: "a photo taken at night, in the dark"
- day prompt: "a photo taken during the day, in daylight"

Scoring the 504 development images on the night-minus-day text direction and
comparing with the day/night label assigned at intake from capture time:

**AUC = 0.9991**  (229 night, 275 day)

Two conclusions. The frozen embeddings carry real information about the images, so a
weak model result is not an artefact of broken features. And the day/night labels,
which were assigned from capture time rather than from the pixels, agree almost
perfectly with what the images actually look like.

Requires network access for the text encoder, so this is not part of
`make reproduce-interim`.
