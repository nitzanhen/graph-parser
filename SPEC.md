# Graph parser: specification

A model that takes a picture of a graph (vertices and edges) and outputs its structure: where the vertices are, and which pairs are connected.

The project exists to learn computer vision and ML. When a choice trades learning value against speed or convenience, learning wins. This is why several models are built for the same task.

Items marked *(proposed)* have not been confirmed by the user. Raise them when they become relevant; do not treat them as settled. Everything else is decided.

## 1. Scope

**Now**
- Undirected simple graphs with up to about 15 vertices. Isolated vertices are allowed.
- Vertices are outlined circles or filled dots.
- Edges are roughly straight, with hand-drawn irregularities. They may cross.
- Colour images, 512 x 512.
- Models are trained on synthetic images. Real photos are used mainly for testing.

**Later:** 50 vertices, 100 vertices (sparse, tidy drawings only), directed edges, reading labels, crossed-out lines.

**Out of scope for now:** properly curved edges, graph edit distance as a metric.

### What counts as a vertex

A filled dot, or an outline that reads as a circle. The outline may be uneven, stretched, or not quite closed, as in real handwriting. Lone strokes and small specks are stray marks, not vertices.

**A handwritten "0" is not a vertex**, although it can look just like one. The same goes for "o" and the loops of "6", "8" and "9". The training data includes such characters on purpose, as labels that are absent from the answer. A label must be clearly smaller than the vertices of the same image, and sit next to or inside a vertex, or next to an edge. Otherwise a "0" cannot be told apart from an isolated vertex.

## 2. Data

### Format

Each example is a PNG and a JSON file with the same name.

The JSON is NetworkX `node_link_data`. Nodes have `id`, `pos` and `radius`; edges have `source` and `target`. `pos` is `(x, y)` from the top left. Positions and radii are fractions of the image size. The edges are those actually drawn, so after edge swaps. More fields (seed, base graph name, layout, style, edge offsets) are added together once model training makes them useful, not before.

The PNG depends on the dataset:
- **Training:** only the ink, on a transparent background. Paper and camera effects are added during training, so that a drawing looks different each time it is used.
- **Validation and test:** finished images, so that every model is scored on the same ones.

### Folders

| Folder | Contents | In git |
|---|---|---|
| `data/temp/` | default output of the generator, for experiments | no |
| `data/train/`, `data/val/`, `data/test/` | the synthetic datasets, written only when explicitly requested and never overwritten silently | no |
| `data/real/` | labelled photos, and backgrounds in `data/real/backgrounds/` | yes, since they cannot be regenerated |

### Real photos

No public dataset of hand-drawn graphs with labelled vertices and edges was found (searched in December 2026). The closest are the [FA Database](https://cmp.felk.cvut.cz/~breslmar/finite_automata/version1.0.html), 300 finite automata as pen strokes with their connections, and [CGHD](https://zenodo.org/records/15333233), over 3,000 photos of circuit diagrams without connections.

So the photos are made for this project: people copy generated graphs onto paper by hand, and the pages are photographed. The generated graph then serves as a reference for the edges.

**Labelling**
1. Claude reads the vertex positions, radii and edges from the photo, without looking at the reference graph.
2. The edges are compared with the reference graph, and every difference is shown to the user. It is either a reading mistake or a drawing mistake. The label must match what was drawn, not what was meant to be drawn.
3. The user checks the overlay of every photo.

On 4 synthetic images with photo-like effects, step 1 made no mistakes. It is untested on real photos.

**Amounts** *(proposed)*, counted in drawings, because several photos of one page are nearly the same example:

| Set | Drawings | Purpose |
|---|---|---|
| Early | 10 | compare the generator with reality, find errors |
| Training | 50 to 100 | find errors, later fine-tune |
| Test | 50 to 100 | final scores only, never tuned against |

- Variety matters more than the number: several people, pens, papers and lighting conditions.
- All photos of one drawing go into the same set. Preferably, the people who draw for the test set do not draw for the others.
- With 50 test drawings, a measured share of 50% has a margin of about 14 points either way. With 100 it is about 10.
- Save scaled-down copies without metadata, since phone photos can contain the location.

## 3. Generator

| Stage | Contents | Changes the answer? |
|---|---|---|
| 1. Base graph | vertices and edges, no positions | - |
| 2. Arrangement | layout, edge swaps | swaps do |
| 3. Ink | drawing the vertices and edges, with effects | no |
| 4. Photo | paper, light, perspective, blur, noise | perspective moves the vertices, so `pos` must be transformed too |

### Base graphs

- **Catalogue:** one list in code, easy to extend, without isomorphic duplicates. Cycles, paths, stars, wheels, grids, complete graphs up to 8 vertices, complete bipartite graphs, all trees with 5 to 8 vertices, Petersen, cube, octahedron, icosahedron. Families without a stated limit stop at 15 vertices, and complete bipartite graphs at 10. That makes 117 graphs, of which 61 are trees, counting paths and stars.
- **Random**, with 4 to 14 vertices: trees, bipartite graphs, and `G(n, m)` with m from n-1 to 2n-1, capped at n(n-1)/2. Bipartite graphs get the same number of edges, capped at the number of possible ones, and the smaller part of the bipartition has between a third and half of the vertices, but at least 2.

The size of a dataset is set by counts: `copies` drawings of each catalogue graph, plus a number of random graphs of each kind. Print the resulting mix.

About 10 catalogue graphs are used only for testing. Otherwise a model could learn to recognise, say, the Petersen graph and fill in its edges from memory, and the test would not notice. They are picked by hand among the larger graphs that are not trees, such as Petersen, the cube, and a few wheels and grids. Holding out trees or small graphs would achieve little, because the random graphs produce the same ones. The list must be fixed before the first training set is made.

### Layouts

One is chosen at random for each attempt: spring (`method="energy"`), Kamada-Kawai, circular with shuffled vertex order, bipartite (bipartite graphs only), BFS (connected graphs only), or random positions with a minimum spacing. Vertices keep a margin of 10% of the image on each side.

The bipartite and BFS layouts put the vertices in rows or in columns, with equal probability. Random positions are at least 1/sqrt(n) times half the width of the usable area apart.

Layouts are not rotated, flipped or disturbed. Some drawings look very regular as a result, and the same is expected of real ones.

### Edge swaps

Layout algorithms place connected vertices close together. With the spring layout alone, ranking the vertex pairs of an image by distance predicts its edges with a mean AUC of 0.95, so a model could score well without looking at the edges. Shuffled circular layouts and edge swaps weaken this link. Removing it entirely is not the aim, since real drawings have it too.

A swap removes k random edges, then adds k non-edges whose straight segment is clear of other vertices. Do not add arbitrary non-edges and reject the unreadable results: that leaves mostly sparse graphs.

### Drawing effects

Each effect is applied to a whole image with some probability. If it is applied, its strength is drawn from the given range; if not, it changes nothing. One person draws a whole graph, so strengths are drawn once per image, and the edges and vertices within it vary only slightly in style.

In the table, the probabilities of swaps and wobble are decided. The other numbers are *(proposed)* starting points, to be tuned by eye. More effects may be added later.

| Effect | What it does | Probability | Strength |
|---|---|---|---|
| Edge swaps | see above | 0.3 | 0.1 to 0.7 of the edges |
| Wobble | bends the edge smoothly | 0.8 | w from 0.02 to 0.10 |
| Ripple | adds a sine wave along the edge | 0.3 | amplitude 1 to 3 px, wavelength 30 to 100 px |
| Gap | the edge stops short of its vertex | 0.3 | 0.2 to 0.8 of the vertex radius |
| Shift | moves some whole edges slightly | 0.3 | up to 0.5 of the vertex radius |
| Imperfect vertices | stretched, uneven or unclosed outlines | 0.5 | stretch up to 1.25, opening up to 60 degrees |
| Uneven vertex sizes | radius varies between the vertices of an image | 0.5 | up to 20% either way |

These always vary from image to image:
- vertex radius, 6 to 14 px
- line thickness, 2 to 4 px
- outlined or filled vertices
- ink colours of vertices and edges: black, blue, red, green or pencil grey, each slightly varied. In 70% of the images, vertices and edges have the same colour
- the pen: ballpoint, pencil or marker, with width and darkness that change along each stroke, and dots that may be filled by scribbling

**Wobble** turns the edge from p to q into a cubic Bezier curve. With d = q - p and N = d rotated by 90 degrees (same length as d), its control points are p + d/3 + aN and p + 2d/3 + bN, where a and b are drawn per edge from [-w, w]. The curve strays from the straight line by at most 0.75w times the edge length. Its shape depends on the direction of the edge, so always build it from the smaller vertex id to the larger.

**Outlined vertices** are transparent inside, so edges must be cut off at the outline.

### Readability

A drawing is rejected only if **the answer cannot be uniquely determined from it**, never because it is hard.
- The centres of two vertices are at least the sum of their radii plus 6 px apart, so that an edge between them stays visible.
- Every edge, as drawn, stays at least radius + thickness/2 from the centre of every other vertex. Near-touches are valuable training examples, so do not widen this margin without a reason.
- Each end of an edge is clearly closest to its own vertex.

Two unrelated edges that cross at a very small angle could be read with their ends exchanged. No rule is needed against this so far: with swaps and wobble, only 0.15% of the images have a crossing below 10 degrees, and the worst of 2,736 images could still be traced by eye.

For stretched vertices, use the largest radius. Review these rules by eye whenever an effect is added that could hide the answer.

### Generation loop

1. Fix the base graph and the style (which effects apply, how strongly, vertex sizes).
2. Pick a layout and swap edges. Check readability with straight edges. If it fails, repeat this step. After 50 failures, raise an error that includes the seed.
3. Draw each edge with its effects. If it is unreadable, redraw only that edge with new random offsets, up to 10 times, then fall back to a plain straight edge. Step 2 guarantees that this works.

Step 1 must stay outside the loop. If the graph or style were redrawn after a failure, hard cases would be rejected more often, and the dataset would drift towards small, plain graphs.

Retries can hide bugs and skew the data, so print for each dataset: the average number of attempts, the layouts that were accepted, and the share of edges that fell back to straight.

### Photo effects

They make a drawing look like a photo of a real page, using ordinary image-processing code. `prototypes/photo_effects.py` is a working, commented version of the pen, paper and camera effects.

- **Paper:** plain, ruled or squared, drawn by code. Its lines look like edges, which makes them important. The paper colour is random, with a minimum contrast to the ink.
- **Camera:** perspective, page borders and the table behind them, uneven light, colour cast, blur, noise, JPEG artefacts. No vertex may leave the image.
- **Colour filters:** in some images, a filter over the whole finished image, paper and ink alike: a shift of hue, a change of saturation (down to grey), brightness or contrast. The model should be indifferent to the colours of the background as well as the ink. The ink must stay readable. The probabilities and strengths are still open.
- **Rotation and mirroring during training:** turn the ink by a multiple of 90 degrees and mirror it at random, which gives 8 versions of each drawing without cutting anything off. Do this before the paper is added, and stop mirroring once the images contain labels. As with perspective, `pos` must be transformed too.
- **Cast shadows:** in some images, a shadow with a visible edge, like that of a hand or phone. Its edge can look like a drawn line. Multiply the light by a factor below 1 inside a random polygon with blurred edges. Suggested values *(proposed)*: probability 0.3, factor 0.5 to 0.85, edge blur 2 to 15 px. The ink must stay readable inside the shadow.
- **Photographed backgrounds:** whiteboards and blackboards, and blank pages if the drawn paper proves not good enough. They already contain real light and noise, so add little or none. On a blackboard the ink must be light, with a grainy, chalk-like stroke. Keep some backgrounds for testing only.
- **Clean images:** a share of the images has a plain background and no camera effects.

**Added later, when errors on real photos call for them:** edges that run into the vertex, lines drawn twice, slightly misplaced vertices in some images, other writing on the page.

AI-generated images are not used, because an image model may add, drop or move edges, so the answer would no longer be certain.

### Sizes and units

- All lengths in this document are in pixels of the finished 512 x 512 image. The ink is drawn and saved at 1024 x 1024, because OpenCV only draws whole-pixel line widths and the tilt in stage 4 blurs the ink a little. At 512, lines come out too thick and soft.
- In memory, positions and lengths are always in those 512-pixel units. Only two places convert: `storage.py` (to and from fractions) and `render.py` (times 2). Mixing units is an easy mistake here, and a silent one: the readability check then rejects everything or nothing.

### Speed

The generator must make 100,000 images in a reasonable time, well under an hour on the laptop. That corresponds to roughly 50 ms per image and process for stages 1 to 3, and 20 ms for stage 4. These two numbers are a guide, not a limit: do not complicate the code to meet them. A prototype with all these effects already met both.

- Each image has its own seed, derived from the dataset seed and the image's index, so images can be made in parallel with the same result.
- Check readability with NumPy arrays instead of Python loops, which are about 100 times slower for 100 vertices.
- In stage 4, scale down to 512 px first, then blend and light the image.

### Correctness

- Swaps keep the number of edges unchanged.
- Every saved drawing passes the readability check.
- The same config and seed give the same dataset. Each stage has its own random stream, so changing one stage does not alter the others.

Asserts cannot tell whether an image matches its answer. After each change to the generator, look at about 20 overlays: the saved answer drawn over the saved image, both read back from disk.

### Code layout

In `src/graph_parser/generator/`:
- `drawing.py`: the data passed between the stages, `Style` and `Drawing`
- `catalogue.py`: base graph list, random graphs
- `layout.py`: vertex positions and the readability checks (geometry only)
- `effects.py`: edge swaps, edge effects, vertex effects
- `render.py`: draws the finished geometry as ink
- `pixels.py`: stage 4, paper and camera
- `dataset.py`: config, generation loop, and a preview of finished images

In `src/graph_parser/`, because real photos, metrics and models need it too *(proposed)*:
- `storage.py`: saving and loading examples, and overlays

Each dataset has its own `Config` (probabilities and ranges). A `Style` holds the values drawn for one image, and a `Drawing` holds the final graph, positions, edge paths and vertex shapes.

## 4. Evaluation

All models are scored by the same code, on the same test sets.

**Matching:** predicted and true vertices are paired one-to-one, within a tolerance of 1 vertex radius *(proposed)*. A predicted edge is correct if both its endpoints are matched and the true graph has an edge between them.

**Scores**, reported side by side, and also separately for small and large graphs:
- Precision, recall and F1 for vertices, and the same for edges.
- The share of graphs that are exactly correct. This stops being informative for large graphs.
- Placement accuracy: the mean error of matched vertices in units of vertex radius, plus vertex F1 at a tolerance of 0.5 radius. Read the mean error next to recall, because a model that finds only the easy vertices gets a low one.
- Close passes. When a true edge u-v passes close to an unrelated vertex w, the typical mistake is to read it as u-w and w-v. Report the share of these edges that are found, and the share of such false edges u-w and w-v that are reported. "Close" means that the straight line from u to v comes within 2 radii of the centre of w *(proposed)*, which is true for about 7% of edges.

**Test sets**
- *Synthetic,* with the same config as the training data.
- *Real photos.*

### How to read the results

**Ideal goal, for all models:** at least 90% of the graphs exactly right, on synthetic images. A user of a finished product would expect the same on real photos. This is a direction to work towards, not a condition for moving on to the next step: the expected ranges below are lower for most models.

**Expected range** *(proposed)*. These are guesses made before any model was built, to help notice when something is off. Each cell gives edge F1, then the share of exactly correct graphs, for models trained only on synthetic images.

| Model | Synthetic images | Real photos, first attempt |
|---|---|---|
| A | 70 to 90%, 15 to 50% | 50 to 80%, 5 to 30% |
| B | 97 to 99.5%, 75 to 95% | 80 to 95%, 30 to 70% |
| D | 90 to 98%, 50 to 85% | 65 to 90%, 15 to 55% |
| E | 85 to 97%, 45 to 85% | 60 to 88%, 10 to 50% |

- **Real photos should improve well beyond the first attempt**, because people read such drawings almost perfectly. The loop in the order of work is how.
- **The share of exact graphs is strict.** A graph with 12 vertices has 66 pairs. If each is right 99% of the time, only about half of such graphs are fully correct. At 99.9% it is about 94%.
- **An edge F1 around 0.85 can be reached without looking at the edges.** Knowing only the number of edges and picking the closest pairs gives 0.84 on spring layouts, and 0.61 after swapping up to 70% of the edges (both measured). A near-perfect score rules out such a model. If a model gets stuck below that, test it on images with swaps always on: a clear drop means that it relies on distance.

## 5. Models

**A. Classical baseline.** Hough transforms or stroke tracing, with no learning. Wobble blurs the peaks that Hough line detection relies on.

**B. Vertices, then edges.** The main model. The details are *(proposed)*, except the backbone:
- Stage 1 is a CNN that outputs a heatmap with a bump at each vertex. The vertices are its local maxima. Almost all pixels are background, so consider focal loss.
- Stage 2 classifies each vertex pair from a strip of features sampled along the segment between them, for example 32 samples along by 9 across. The strip must contain the edge after wobble, ripple and shift. Wobble grows with edge length, so the width must too.
- Train stage 2 on true vertex positions with noise added, so that it tolerates stage 1's errors.
- For large graphs, train on a sample of the pairs: 100 vertices give 4,950.
- Backbone: first a small CNN trained from scratch, then a pretrained ResNet-18 in its place, and compare the two, especially on real photos. Use its early, high-resolution layers, because a vertex is only 12 to 28 px wide.

B is expected to do best at this scale, because it is told that an edge lies along the line between two vertices. That is also its limit: properly curved edges would leave the strip.

**D. End-to-end transformer** (DETR, Relationformer). Learned slots predict the vertices as a set, and pairs of slots predict the edges. Hungarian matching makes the loss independent of vertex order. The number of slots caps the number of vertices.

**E. Image to sequence.** Generates vertices and edges token by token, in a fixed canonical order. It handles labels naturally, but gives no clean confidence per edge and tends to stop early.

**Training D and E** takes far more than B: a guess is hundreds of thousands of synthetic images and several days on one GPU, against 10,000 to 30,000 images and a few hours. Ways to reduce it *(proposed)*: reuse B's trained backbone, use a faster-learning variant such as Deformable DETR, and start with graphs of 4 to 6 vertices. Training on 5,000, 20,000 and 80,000 images and comparing the scores shows whether more data would help.

**Getting D and E towards the ideal goal** *(proposed)*, in the order to try:
- Give them high-resolution image features. DETR normally sees the image at 1/32 of its size, where a whole vertex is smaller than one cell.
- In D, let the part that predicts edges look at the image between the two vertices, as B does, instead of only at the two slots.
- Only then add data. The error usually falls slowly, as a small power of the number of images, so data alone is an expensive way to remove errors.

**Starting from trained models** *(proposed)*. To be decided when each model is reached:
- D: a detector of the DETR family that was already trained on photos, with its output for object classes replaced and the edge prediction added. Only the edge prediction then starts from zero.
- E: an open vision-language model, fine-tuned on our images. Whether this replaces training E from scratch or is compared with it is open. It needs a rented GPU.

**Making E's mistakes less costly** *(proposed)*. E writes each token based on the ones before it, so an early mistake can cause others. Options:
- List the neighbours of every vertex, so that each edge appears twice. Every step then decides less, and an edge that appears only once is a sign of a mistake.
- Put deliberate mistakes into the sequences that E is trained on.
- Train a second pass that receives the image and a draft answer, and corrects it. The generator can supply the faulty drafts.

There is no model C: segmentation followed by tracing was considered and dropped.

## 6. Order of work

1. **Generator, basic version:** the whole path from base graph to saved ink and answer, with plain dots, edge swaps, wobble as the only effect on the shape of edges, the generation loop and the overlays.
2. **Generator, all other drawing effects.** The user collects the 10 early real drawings around this time, to compare them with.
3. **Generator, photo effects,** and the preview. `prototypes/photo_effects.py` can then be deleted. The user also takes photos of blank pages and of empty boards.
4. **Metrics,** tested on small hand-made cases.
5. **Model A.**
6. **Model B.**
7. **Distractors** in the training data: labels, including "0", and stray marks.
8. **Real photos, as a loop:** run the model on the early and training drawings, sort the errors by cause, fix the most common one (usually in the generator), and repeat. Fine-tune on the training drawings only after this stops helping, because afterwards they no longer show the model's real errors.
9. **Model D.**
10. **Extensions,** see Scope.
11. **Model E.**
12. **Optional: compare with a general-purpose frontier model.** Claude labelled the photos, so use only those whose edges were confirmed by the reference graph or the user.

## 7. Tools and hardware

- PyTorch and OpenCV, managed with `uv`.
- Python 3.13, to match Colab. The minimum versions in `pyproject.toml` are loose for the same reason: Colab ships older packages (NumPy 2.1), while `uv add` requires the newest ones by default. NetworkX must be at least 3.6, because older versions save edges under `links` instead of `edges`.
- An RTX 3050 laptop GPU with 4 GB of memory, and a PC with a GTX 1650. When these are not enough, use Colab rather than Kaggle; a small payment is acceptable. Colab has few processor cores, so avoid generating whole drawings during training there.
