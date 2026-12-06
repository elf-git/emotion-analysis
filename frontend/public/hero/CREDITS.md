# Hero photo credits

Both photos are by **Pavel Danilyuk** on Pexels, from the same studio session.
They are used under the [Pexels License](https://www.pexels.com/license/): free to use, no attribution required.
Credit is given here anyway.

| File | Expression | Source |
| --- | --- | --- |
| `neutral.jpg` | Neutral (always visible) | https://www.pexels.com/photo/8638698/ |
| `joy.jpg` | Smiling (revealed under the pointer) | https://www.pexels.com/photo/8638709/ |

Changes: resized to 2400 × 1600, mirrored horizontally so the face sits right of centre, recompressed as JPEG.

## Edits

Both photos are mirrored the same way and cropped to 2400×1600. The smile photo is registered onto the neutral one so the two layers overlap: first a similarity transform from SIFT matches (OpenCV, RANSAC), then a smoothed DIS optical-flow warp for the small change in head position. It also has a warm colour grade so the pointer trail shows over the background as well as the face.
