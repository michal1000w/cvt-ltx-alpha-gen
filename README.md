# LTX Alpha Gen for DaVinci Resolve

**Local, stable AI roto for DaVinci Resolve. Free, on your Mac.** An OFX plugin
for DaVinci Resolve and Fusion Studio that makes an alpha matte for a clip with
Lightricks' LTX-2.5 Alpha Gen model.

**Source version 1.74 uses native MLX on Apple Silicon.** The transformer is the
distilled 22B model in MLX 8-bit format, with the Alpha Gen adapter and diffusion
VAE. Setup, text encoding and inference use MLX; PyTorch is not installed by the
new setup. The published 1.73 installer below predates this change. Build from
source for the MLX version.

From [Creative Video Tips](https://creativevideotips.com), ported by Chadwick
from [LTX Alpha Gen OFX for Flame](https://github.com/flamelogik/Flame_LTXAlphaGen_OFX)
by Jan Klier, maintained by [Logik.tv](https://logik.tv). This is an independent
port, not made or endorsed by Lightricks or Blackmagic Design.

## Download

### [Download the installer: LTXAlphaGen-1.73.pkg](https://github.com/creativevideotips/cvt-ltx-alpha-gen/releases/download/v1.73/LTXAlphaGen-1.73.pkg)

### [Download the guide (PDF)](https://github.com/creativevideotips/cvt-ltx-alpha-gen/releases/download/v1.73/LTX_Alpha_Gen_Guide.pdf)

These links download the files straight away. You won't find the installer in the list of code files above: GitHub keeps it on the [Releases page](https://github.com/creativevideotips/cvt-ltx-alpha-gen/releases/latest), under **Assets**. The installer is only the plugin, and you also need to [download the models](#setup-download-the-models).

![The first, middle and last matte of a shot of a circular saw and an arm](fusion_studio_first_mattes.png)


## Is it for you?

- **Try Magic Mask first.** Resolve's Magic Mask is far faster, so use it first.
  When its matte isn't good enough, use LTX Alpha Gen for the more precise work.
- **Mac with Apple Silicon only.** It runs the model on the Mac's GPU. There is
  no Windows, Linux or NVIDIA version.
- **macOS 15 (Sequoia) or later.** The plugin is built for macOS 15, and the installer
  will not install on an older macOS.
- **Tested with Resolve Studio and Fusion Studio.** It has not yet been tested in the
  free version of Resolve. Magic Mask is Studio-only, but any roto or garbage matte
  works for [Guided ROI](#choosing-the-subject-guided-roi).
- **Memory depends on resolution and chunk size.** The MLX transformer uses 8-bit
  weights and keeps both video and audio branches during denoising. Chunk Size
  Auto uses a conservative MLX memory allowance. The older MPS memory measurements
  do not describe this backend.
- **It takes time.** Expect several minutes for a short HD clip on a fast Mac
  ([measured speeds](#size-and-speed)). The GPU stays busy, so playback is slow
  while a job runs.
- **It needs disk space.** About 43.4 GB for the MLX models, plus the runtime and
  matte cache. Existing MLX files can be linked instead of copied.
- **It needs Apple's Command Line Tools,** a free download from Apple
  ([Setup](#setup-download-the-models) covers it). You don't need to install Python:
  Setup brings its own.

## Install

1. [Download the installer](#download) from the top of this page.
2. Quit Resolve and Fusion Studio, then double-click the pkg. It is signed and
   notarized, asks for your admin password, and installs into
   `/Library/OFX/Plugins`.
3. Start Resolve. The node is in the Fusion page under Effects > OpenFX >
   Creative Video Tips > LTX Alpha Gen.

## Setup: download the models

The installer is only the plugin. The models are a separate download from
Hugging Face, and Lightricks asks each person to accept their terms, so you need
a free Hugging Face account.

First, install Apple's Command Line Tools if you don't have them. In Terminal, run
this and follow the window it opens. If it says they are already installed, carry on.

```bash
xcode-select --install
```

The Command Line Tools also provide the system Python used to start Setup.

The rest happens in the node's **Setup** section.

1. Press **View Licence**, then tick **I Accept**.
2. Press **LTX-2.5 Model Page** and **Alpha Gen LoRA Page**. Each one opens its
   page in your browser. Log in or sign up, and accept the terms in the box near
   the top. Access is granted at once. Do both pages: if you miss one, Download
   stops with "Hugging Face refused the download (HTTP 403)".
   - https://huggingface.co/Lightricks/LTX-2.5
   - https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen
3. Press **Token Page**, or go to https://huggingface.co/settings/tokens. Choose
   **Create new token**, type **Read**. The name is only a label for you. Copy the
   token (it starts with `hf_`).
4. Paste it into **Hugging Face Token** and press Return.
5. Check the **Model Folder** (by default `~/LTX-2.5`). If you already
   have the MLX model files, for example in a Hugging Face `hub` folder, set **Existing
   Models** to that folder: matching files are checked and copied instead of
   downloaded. Tick **Link Existing Models** to link to them instead of
   copying them, which saves up to 43.4 GB, as long as that folder stays available.
6. Press **Download**. A window shows the progress. It installs its own Python
   and everything the model needs into the Model Folder, separate from anything
   else on your Mac, then downloads the models and checks every file. Keep every file in the folder,
   including the `.verified` ones.

Setup combines the pinned `mlx-community/ltx-2.5-mlx-q8` component pack and
`mlx-community/ltx-2.5-mlx-ditq8` distilled transformer, then adds Lightricks'
Alpha Gen LoRA. A hub folder containing both snapshots can be selected directly.
The exact revisions and SHA-256 hashes are in `src/helper/mlx_model_manifest.json`.
Existing Torch setups need to run Setup again; their old model files are left in
place. MLX mattes and prompt embeddings have separate cache identities.

**About the token:** it is used for this download only and is never stored. The
field clears as soon as Download starts. Keep it private, because with it someone
can download anything your account can. Once the models are on every Mac, you can
revoke it on the same page. If you record your screen, blur it or use a throwaway
token.

Once Setup is complete, these controls hide themselves. Tick **Show Setup Options**
to bring them back.

### Disk space

Every Mac uses the same approximately 43.4 GB MLX pack. Setup does not create a
second FP16 transformer. Allow additional space for the Python runtime, downloads
and matte cache. With Link Existing Models, only missing files need extra space.

## Using it

Work on the Fusion page or in Fusion Studio, in HD:

```
MediaIn1 (or Loader) → Resize 1920×1080 → LTX Alpha Gen → Bitmap (Channel: Alpha) → mask
```

1. Press **Process**. The host pauses for a couple of seconds while it hands over
   the frames, then the job runs on its own with a progress window and Cancel.
   Status follows it, and the viewer updates when it is done.
2. Use the matte. A **Bitmap** node (Channel: Alpha) turns it into a mask, and masks
   scale to whatever they are applied to, so it works on the full-resolution picture:
   - **Grade the subject:** the Bitmap into a ColorCorrector's effect mask on the
     original MediaIn.
   - **Cut it out:** a MatteControl with the original as Background and the Bitmap
     in Garbage Matte, with Invert on, then a Merge over a new background.

### Feed it Rec.709

The model expects normal Rec.709 video, and the plugin passes on the pixels as they
arrive. Log footage still gives a good matte, but in a side-by-side test on one shot,
the matte from a Rec.709 picture was better. So convert before the node, and use its
matte on your untouched footage: source > Color Space Transform (log to Rec.709) >
LTX Alpha Gen, then take the matte to the original branch.

## Choosing the subject: Guided ROI

There is no text prompt: the model picks the main subject of what it sees. To choose
the subject, connect a mask of it (a Magic Mask, roto or even a rough shape) to the green
**Subject Mask** input. Or give the picture coming in an alpha that marks the subject:
both work the same, and below both are called the input alpha. A connected Subject Mask
is used in place of the picture's alpha. It does three things:

- **Which subject the model mattes.** With **Guide With Alpha** (on for new nodes), the
  alpha steers the model to that subject: other people and objects drop out, and the
  model still draws the edges, hair included. The alpha is grown and softened first
  (**Guide Grow**, 20 px at HD), so a rough mask is enough. In a test with four people
  in a street, a mask on one of them cut everything else from the matte, and a rough
  moving rectangle on a man the model had ignored gave a clean full-body matte.
- **Where the model looks.** The model only sees a crop around the area the alpha
  covers over the whole clip, plus a margin. That is much faster. A mask that sweeps
  across half the frame makes a big crop.
- **What you keep.** **Multiply by Input Alpha** (on by default) trims the matte to
  your mask, instantly.

The simplest way is the Subject Mask input:

```
Loader1 ───────────────────────────────→ LTX Alpha Gen (yellow)
   └→ MagicMask1 (or a B-Spline) ───────→ LTX Alpha Gen (green Subject Mask)
```

With a Subject Mask or an Occlusion Mask connected, Process first has Fusion draw the node
over the range to read the frames and their masks (Fusion gives a mask input only at the
frame on screen otherwise), then starts the mattes by itself. Don't play or scrub until
Status says "Processing". Each Process reads them again, so a changed mask is never missed.

The other way, the alpha of the picture, also works (comps made before the Subject Mask
input use it). The alpha has to come with the untouched picture: the plugin uses the
picture coming in as the model's input, so don't cut it out (premultiply) before the node.

```
Loader1 ─────────────────────── Background ┐
   └→ MagicMask1 ─────────────── Foreground ┴→ MatteControl1 → LTX Alpha Gen
```

1. Magic Mask the subject. A quick, rough mask is fine for the guide.
2. **MatteControl:** Background = the original picture, Foreground = the mask.
   Matte: Combine **Combine Alpha**, Combine Op **Copy**, **Post-Multiply Image off**.
   (Check with the viewer's color channels: the whole picture should be there, not
   black around the subject.)
3. Press Process. **Model Crop** shows the crop size, for example "Crop 1280x1024".

With Multiply by Input Alpha on, a tight mask also cuts the hair at the mask's edge:
grow the mask a little (ErodeDilate), or turn Multiply off and let the guide do the
work.

**Something in front of the subject.** The **Occlusion Mask** input is for an object
closer to the camera than your subject, in front of it: a person walking past, an arm,
a pole. The guide reaches a little past your mask, so where that object overlaps the
subject, the model can matte a strip of it. Connect a mask of the object in front (a
second Magic Mask) to the Occlusion Mask input (the third input, pink in Fusion): it is taken out of the guide, and cut
from the matte where it is solid. The soft edge between the two stays the model's. The
input is on the node in Fusion Studio and on Resolve's Fusion page.

**Small or distant subjects.** **Crop Scale** (Speed and Quality) scales the crop up
2x or 3x for the model and the matte back down, for more detail on edges, hands and
gaps between people. As a rule of thumb at HD: 3x for a subject under about 300 px
tall, 2x up to about 500 px, off above that. It costs about as much as an HD job, and
a crop that would end up bigger than HD is scaled less.

A small subject in a UHD shot can be processed at full resolution with Guided ROI,
without a Resize, as long as the crop is no bigger than about an HD frame in area.

## The controls

**Alpha Gen**

| Control | What it does |
|---|---|
| Process | Makes mattes for every frame of the comp, the render range in Fusion Studio, or the frames between [Render Start and Render End](#part-of-a-long-shot). |
| Status | What the node is doing, or why it stopped. |
| Output | **Source + Matte Alpha** (default): the picture with the matte in its alpha. **Matte**: the matte in RGB and alpha. **Overlay**: the picture with the matte in magenta, to check it. **Pixel Spread + Matte Alpha**: like Source + Matte Alpha, but the contaminated edge pixels (where the old background shows through hair, motion blur and soft edges) get the subject's own colour, spread out from its solid part, so no colour or detail of the old background comes along into a new one. |
| Post-Multiply Image | On (default): the picture is multiplied by the matte, ready for a Merge. Off: the picture untouched. |
| Pixel Spread Erode | For Pixel Spread only: how many pixels the solid part of the matte is eroded before its colour is spread out (default 1). Raise it if the solid part's own edge still carries a rim of the old background. |
| Pixel Spread Fade | For Pixel Spread only: how many pixels the original picture takes to fade into the spread colour, further in (default 2). The fade stays inside the solid part, so it brings no background back. |
| Pixel Spread Blur | For Pixel Spread only: blurs the picture where the spread colour and the original meet (default 0, off), blending only the subject's own pixels. Useful on soft or motion-blurred subjects. |
| Alpha Black Clip | Matte values at or below it become 0 (default 0.005). This clears the faint haze the model leaves in the background. |
| Alpha White Clip | Matte values at or above it become 1 (default 0.995), so the inside of the subject is solid. Soft edges stay soft. |

None of these except Process needs reprocessing.

Pixel Spread has no detail of its own in soft edges: thin hair strands and motion-blurred
edges carry the subject's smooth colour, with their shape coming from the matte.

**Render Range and Saved Output** (see [Part of a long shot](#part-of-a-long-shot))

| Control | What it does |
|---|---|
| Render Start, Render End | Process makes mattes for these frames only. 0 means from the start or to the end. Resolve's yellow render range bars don't limit Process; Fusion Studio's render range does, and these narrow it further. |
| Set Render Start, Set Render End | Take the frame on screen. |
| Save After Process | Save by itself when the mattes are done. On for new nodes; off in comps saved before. Untick it while trying out settings: each Process saves a new version and adds new tools. |
| Save | **Matte Only** (default): small files, and the picture stays live. **Picture + Matte**: what the node puts out, in one Loader. Choose it for Pixel Spread, whose edge colors are in the picture. |
| Save Output | Saves the render range as an EXR sequence and adds a Loader that plays it at exactly those frames, with Matte Only also a Matte Control that cuts your picture out with it. Each save is a new version. |
| Stop Saving | Ends a save that is running. Nothing is kept of it. |
| Output Folder | Where the files go. **ProjectMedia:** is the project's media location in Resolve, **Comp:** is the comp's folder in Fusion Studio. A full path works too. |

**Speed and Quality** (the defaults are fine)

| Control | What it does |
|---|---|
| Chunk Size | **Auto** (default; leave it there), **Half (73)** or **Quarter (33)** frames per model run. Auto picks the longest that fits the MLX memory estimate, up to 145 frames. Shorter chunks need less memory, but join at more seams. |
| Crop Scale | With an input alpha: **Off** (default), **2x** or **3x**. Scales the crop up for the model and the matte back down, for more edge detail on small or distant subjects ([Guided ROI](#choosing-the-subject-guided-roi)). A crop that would end up bigger than HD is scaled less. Needs Process. |
| Engine | **MLX / LTX-2.5 distilled 8-bit**. The model pack fixes the weight format. Legacy Weights values in saved compositions are retained for compatibility but do not switch the MLX model. |
| Merge | How chunks join where they overlap. **Flow Warp** (default) lines up moving edges with optical flow while dissolving, so they slide instead of doubling. **Dissolve** is a plain cross-dissolve; try it if Flow Warp ever smears an edge. |
| Seams | The frames where the last Process joined two chunks. Check moving edges there with Output on Matte. |
| Frame Hold | For fast motion (a running leg, a whip pan). **2x** or **4x** repeat each frame so the model sees less motion per step, for sharper edges and a more solid core, but processing takes about 2x or 4x as long. Leave it **Off** for most shots and try 2x on a final shot with fast motion. 4x is rarely worth it. |
| Skip Memory Check | Process even when the memory estimate says the clip won't fit. The estimate is cautious, so it may work. If not, macOS swaps to disk and the job slows down badly or fails, but nothing is damaged. |

**Guided ROI**

| Control | What it does |
|---|---|
| Model Crop | The crop the model saw at the last Process. |
| Multiply by Input Alpha | Trims the matte to the input alpha. Instant. On by default. |
| Guide With Alpha | The input alpha steers the model to that subject. On for new nodes. Needs Process. |
| Guide Grow | How far the guide reaches past your mask, in pixels at HD (default 20), so hair outside a tight mask is still matted. Lower it when the subject is next to someone else. Needs Process. |
| Subject Mask (input) | Green. A mask of your subject (white = subject): used in place of the picture's alpha for the crop, the guide and Multiply by Input Alpha. Optional. |
| Occlusion Mask (input) | A mask of an object closer to the camera, in front of the subject: taken out of the guide and cut from the matte where it is solid. |
| Crop Margin | Extra pixels of context around the alpha's area (default 64). Raise it if the matte is cut off in a straight line at the crop edge. Needs Process. |

**Cache**

Mattes are kept on disk, about 4 MB per HD frame, and renders reuse them. A real change
before the node (a grade, the Resize, a trim, another clip) needs a new Process. **Purge
Cache** deletes this node's mattes and **Purge All** deletes everyone's. **Cache Limit**
(default 50 GB, about 12,000 HD frames) is the most the cache may grow to: the least
recently used mattes go first, and mattes unused for 30 days are deleted too.

**Refresh** is rarely needed: if the viewer still shows MAKING MAGIC after a job has
finished, it picks up the new mattes without reprocessing.

## Part of a long shot

When only part of a shot needs a matte, process just that part and use it from files, so the
rest of the shot still renders:

1. Go to the first frame you need and press **Set Render Start**, then to the last and
   press **Set Render End**.
2. Press **Process**. With **Save After Process** ticked, the matte is saved when it is done.
   With it off, check the matte, set the Alpha Clips, and press **Save Output**.

Fusion renders those frames once. The files are numbered like the comp. To the left of the node,
a little lower, a Loader appears, holding exactly those frames, going into a **Matte Control** that also takes the picture
coming into the node. Use the Matte Control in place of the node: its picture is still live, so
color changes upstream come through. Its Combine setting is keyed, so it uses the matte on the
saved frames and is clear (empty) on all others, and nothing stops the render. If you move the
Loader in time, move those four keys with it.

With Save on **Picture + Matte** there is only the Loader, with the cut-out picture in it. The
files are much larger (about 18 times on a test shot).

Don't play or scrub until Status says it is saved. Save Output works on the Fusion page and in
Fusion Studio, not on the Edit and Color pages. In Resolve it needs Preferences > System >
General > External scripting on Local. If only the Loader can't be added, the files are still
saved and Status says where.

## Check your renders: frames without a matte

A frame that has no matte shows **MATTE MISSING** in the viewer. It shows **PICTURE
CHANGED** if the picture coming in has changed since Process.

**That text can end up in your render:**

- **Fusion page and Fusion Studio:** a render stops at the first frame with no matte
  that it has to draw. But frames you have already viewed in this session can be saved
  with the text in them, and a Deliver made up only of such frames reports Complete.
- **Edit and Color pages:** a Deliver always carries the text on those frames and
  reports Complete.

So process the whole range you are rendering, and check the result.

## Edit and Color pages

The plugin also works as an effect on these pages.

- **Adding it:** on the Edit page, drag it onto the clip, or select the clip and
  double-click the effect. On the Color page, drag it onto a node.
- **Frames:** these pages count edit frames from 0, while the Fusion page counts source
  frames, usually from 1001.
- **After a job:** if the viewer still says MAKING MAGIC or shows an old picture, move
  the playhead one frame.
- **While a job runs on the Color page:** the viewer shows the picture rather than
  MAKING MAGIC. The progress window and Status show that it is running.
- **Remote grades:** a node on the Color page goes into the clip's grade. With a remote
  grade, that changes the clip on every timeline sharing it. To try the plugin, switch
  the clip to a local version first.
- **To see the matte on the Color page:** set Output to Overlay or Matte.

## Slow-motion clips

The Fusion page works on source frames, not edit frames. A clip shot at 120 fps in a
24 fps timeline has about 5 source frames per edit frame: a 21-frame clip was 101 frames
to process. Check the frame count in Status, and use Render Start and Render End to try
a section first.

Mattes from an earlier Render Start/End range stay in the cache, but two ranges
processed separately aren't blended where they meet. For a finished shot, process the
whole shot at once.

## Size and speed

MLX runs eight denoising steps at the padded source resolution, then decodes the
matte with the diffusion VAE. Smaller pictures, Guided ROI and shorter chunks
reduce work. The model limit is 145 frames, including Frame Hold repetitions.
MLX does not use MPSGraph's previous 170 megapixel-frame tensor limit.

The default is the distilled **22B 8-bit transformer** from `ltx-2.5-mlx-ditq8`;
the `ltx-2.5-mlx-q8` pack supplies the text encoder and other components. The
transformer is still 22B parameters: quantization reduces its weight file to
20.6 GB, and distillation reduces denoising to eight steps. Empty-prompt
embeddings are cached once. The transformer and fused Alpha Gen adapter are
reused between chunks, with GPU memory released when the job finishes.
The decoder uses fused Metal attention and returns float mattes directly.

These speed choices preserve the eight-step Alpha Gen recipe, joint audio/video
denoising, source resolution and diffusion decoder. Four-bit weights, skipped
steps and approximate attention caches are not enabled without an Alpha Gen
quality comparison. The quantized pack is pinned; Setup does not silently choose
a different model when another pack appears online.

The memory estimate is a conservative planning allowance, not a measured fit for
every Mac. Logs report MLX peak allocation and elapsed time. A speedup over the
previous PyTorch/MPS worker must be measured on the same clip and hardware;
changing frameworks alone does not establish it.

Local validation on an M3 Ultra with 512 GiB unified memory (MLX 0.32.2,
synthetic moving-subject clips, cached prompt embeddings):

| Input | Elapsed | Peak MLX allocation + allocator cache |
| --- | ---: | ---: |
| 512×512, 33 frames, complete OFX job | 66 s | 30.9 GiB |
| 1920×1080, 9 frames, worker smoke test | 242 s | 56.0 GiB |

The full-HD matte's mean absolute error against the synthetic reference was
0.004. Repeated guided chunks with Frame Hold and a reused transformer produced
byte-identical mattes. These checks establish basic correctness; real footage
with hair, transparency and motion blur still needs shot-specific review.

On a 64 GB Mac, use Guided ROI or smaller input pictures: the current MLX path's
full-HD memory allowance exceeds that budget. Auto plans on the Mac's size, less
about 8 GB for Resolve and macOS. Close other apps before Process; the memory
check compares the planned job with what is available now.

## Known limits

- **The matte follows the exact pixels.** The same frames give the same matte, but the
  model is very sensitive: a host can hand over slightly different pixels of the same
  clip (Resolve and Fusion Studio decode a .mov differently, and a decode can change
  between sessions), and the model then draws a slightly different set of strands. Both
  are valid, but for mattes that repeat exactly, feed the node an image sequence (EXR or
  DPX) rather than a movie file. The log shows a fingerprint of the frames each job
  received, so two renders can be compared.
- **Seams.** Long clips are made in chunks, and the model may pick a slightly different
  subject in each. Check the frames listed under Seams.
- **A tight guide next to a big object.** When the subject touches a large solid object
  the guide leaves out (a toy right beside a robot, for example), the model can invent
  shapes there for a few frames, such as a shifted copy of the subject. For subjects in
  a cluster like that, turn Guide With Alpha off and keep Multiply by Input Alpha on, or
  loosen the mask.
- **Matte haze shows in Pixel Spread.** Faint matte haze around the subject (a few
  percent) carries the subject's colour in Pixel Spread. Raise Alpha Black Clip a
  little, or guide the model with a mask.

## If something goes wrong

**Collect Logs** in Setup writes a support bundle (logs and system details) to your home
folder. The log itself is `~/.cache/ltx-alphagen/logs/ltx-alphagen.log`.

## Uninstall

Delete these. The last three hold the models, mattes and settings, and only exist once
you have used the plugin.

- `/Library/OFX/Plugins/LTXAlphaGen.ofx.bundle`
- `~/LTX-2.5` (or your Model Folder)
- `~/.cache/ltx-alphagen` (and your Cache Folder, if you changed it)
- `~/.config/ltx-alphagen`

## Build from source

You need the Xcode Command Line Tools and cmake (`brew install cmake`). Quit Resolve first.

```bash
./build.sh --systest
```

```bash
./install.sh
```

The source is in `src/`, and every change from the Flame version is listed in
`src/CVT_PORT.md`.

## Licences and credits

- **The plugin** is open source under the Mozilla Public License 2.0 (`src/LICENSE`),
  the licence of the Flame plugin it is based on. See `src/NOTICE`.
- **The original plugin:** LTX Alpha Gen OFX for Flame, copyright 2026 Jan Klier, donated
  to and maintained by Logik.tv.
- **The models are not included.** Setup downloads them from Lightricks under the LTX-2.x
  Community License, which is free below USD 10M annual revenue. Above that, a paid
  Lightricks licence is required.
- **The port:** Chadwick, [Creative Video Tips](https://creativevideotips.com).

DaVinci Resolve and Fusion Studio are trademarks of Blackmagic Design.
