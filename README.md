# FaceGuard

Offline face detection, tracking and redaction for images and videos.

FaceGuard finds faces in a photo or short video, lets you pick which ones to
hide, and exports a redacted copy. All processing happens locally on your CPU.
The main workflow works offline once set up. The optional Gemini review
assistant uses an API key and an internet connection.

## Why

Anyone filming in a public space records bystanders who never consented.
Manually keyframing a blur over every face in a video editor is slow enough
that most people skip it. Facial images are personal data under India's DPDP
Act 2023 and under GDPR, and sending faces to a cloud service in order to
protect them is self-defeating. Hence: local only.

## Features

- Face detection using YuNet (a small CNN) via OpenCV's `FaceDetectorYN`
- Optional Haar cascade detector as a classical baseline for comparison
- Face tracking between detections using pyramidal Lucas-Kanade optical flow,
  with CSRT and KCF as alternatives
- Three redaction modes: Gaussian blur, pixelation, solid fill
- Per-person selection — tick a face once, it stays hidden through the clip
- Manual box drawing to cover anything the detector missed
- Preview before export; optional audio preservation via ffmpeg mux
  (`--keep-audio`), with the voice kept, pitch-shifted or muted (`--voice`)
- Backfill: a face first found mid-clip is also hidden on the frames before
  its first detection, by tracking it backwards (on by default)
- Self-check: every export is re-scanned with the detector, and any face it
  can still find inside a hidden region is reported (`--verify` in the CLI)
- Optional extras: text redaction for number plates, badges and signs
  (`--text`); a profile-face detector (`--profile`); re-linking people who
  reappear after being hidden (`--reid`); Hungarian matching
  (`--association hungarian`); parallel analysis of long videos (`--workers`)
- Reversible redaction for photos: the hidden pixels are kept in an
  AES-256-GCM encrypted `.fgvault` file next to the export (`--vault`,
  undo with `--restore`)
- Save a review and resume it later (UI)

## Install

Requires Python 3.10+ and `ffmpeg` on your PATH.

```bash
git clone https://github.com/testing-archit/FaceGuard.git faceguard
cd faceguard
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_model.py   # only if models/ is missing; the model is committed (~224 KB)
```

### Or: double-click

Install Python 3.10+ and ffmpeg, then double-click **`FaceGuard.command`**
(macOS), **`FaceGuard.bat`** (Windows) or run **`FaceGuard.sh`** (Linux). The
first start creates the environment and installs components (needs internet
once); later starts are offline and open the app in your browser.

To enable the optional allow-list (leave chosen people visible), run once:
`python scripts/download_model.py --with-allowlist` (38.7 MB).

`opencv-contrib-python` is required, not `opencv-python`. The CSRT and KCF
trackers live in the contrib build. If both are installed, uninstall both and
reinstall only the contrib wheel.

## Usage

### UI

```bash
streamlit run ui/app.py
```

Opens on `http://localhost:8501`, bound to this machine with Streamlit usage
statistics disabled (`.streamlit/config.toml`).

1. Upload a photo or video and press **Detect faces**.
2. **Review.** Click a face on the image to hide or show that person; drag on
   the image to cover a face the detector missed (fine-tune the box in the
   panel, and for video choose whether the tracker follows it, it holds
   still, or it moves to an end-frame box). The People list has thumbnails,
   toggles and delete for false positives.
3. **Video.** Scrub with the slider or click the timeline. The flag buttons
   jump between frames where a box is a tracker estimate the detector did not
   confirm: those are the frames to check.
4. **Export.** Switch the view to Preview, then render. Download the file and,
   optionally, a JSON redaction log of what was hidden where. Audio is dropped
   unless you turn on **Keep original audio**; metadata is never copied.

The **Batch photos** tab redacts many photos at once and returns a ZIP.
Presets (Maximum privacy, Balanced, Fast) set several options together.

The **Optical Flow Lab** page in the sidebar connects the Lucas–Kanade tracker
to its underlying equations. Change movement, lighting and image texture to
inspect spatial/temporal gradients, the brightness-constancy residual and the
aperture problem. It is an interactive explanation; exports continue to use
the production tracker in `core/tracking.py`.

### Optional Gemini review

Set `GEMINI_API_KEY` in your environment or add it to the ignored local
`.streamlit/secrets.toml` file as `GEMINI_API_KEY = "your-api-key"`, then restart
FaceGuard. After detecting faces in a single photo or video, open **Gemini
review assistant** below Export and select **Generate summary and checklist**.
This sends aggregate counts and redaction settings to Google when clicked.
Media, filenames, individual boxes, and face embeddings stay local. The
assistant uses the counts to suggest what to review by eye before sharing.

To ask questions by voice, choose **Connect to Gemini Live** in the same
panel, then **Turn on microphone** and allow browser access. Gemini 3.8 Live
receives a snapshot of the same review statistics when you connect and
streams spoken replies with a transcript. Only microphone audio streams while
the microphone is on. Turn it off to pause sending audio, or choose **End
session** to disconnect. Connect again after changing the review or its settings.

### Reset

**Reset session** deletes the upload and every preview and export.

### Command line

```bash
python cli.py --input photo.jpg --output out.jpg --mode blur
python cli.py --input clip.mp4 --output out.mp4 --mode pixelate \
              --detect-interval 10 --tracker lk --keep-audio
```

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | `pixelate` | `blur`, `pixelate`, or `fill` |
| `--detector` | `yunet` | `yunet` or `haar` |
| `--tracker` | `lk` | `lk`, `csrt`, `kcf`, or `none` |
| `--detect-interval` | `10` | Run the detector every N frames |
| `--conf` | `0.6` | Detection confidence threshold |
| `--padding` | `0.25` | Expand each box by this fraction of its size, per side |
| `--shape` | `ellipse` | `ellipse` or `rect` (hides the whole padded box) |
| `--smooth` | `1` | Video: average boxes over N frames (1 = off) |
| `--backfill` | `10` | Video: track each new face backwards over this many frames (0 = off) |
| `--keep-audio` | off | Mux the original audio back into the output |
| `--voice` | `keep` | With `--keep-audio`: `keep`, `pitch` (a disguise, reversible) or `mute` |
| `--text` | off | Also hide visible text (plates, badges, signs); detected, never read |
| `--profile` | off | Add a Haar profile-face detector for heads turned sideways |
| `--reid` | off | Re-link a face that reappears to its old track (needs the SFace model) |
| `--association` | `greedy` | `greedy` or `hungarian` detection-to-track matching |
| `--workers` | `1` | Video: analyse in N parallel chunks |
| `--verify` | off | Re-scan the export and report faces still detectable in hidden regions |
| `--vault` | off | Image: also write the original face pixels, encrypted, to `OUTPUT.fgvault` |
| `--restore VAULT` | | Undo a vault redaction: `--input` is the redacted image |

The vault passphrase is read from `$FACEGUARD_PASSPHRASE` or prompted for; it is
never taken as an argument, where it would show up in shell history.

`--input` may be a folder: every supported file in it is redacted into the
`--output` folder.

## Evaluation

```bash
python scripts/fetch_samples.py         # public OpenCV test photos (one-time)
python scripts/make_synthetic_clip.py   # 20 s clip, exact ground truth
python scripts/make_crossing_clip.py    # 15 s clip: occlusion, crossing, entry
python eval/annotate.py images data/samples/my_photo.jpg   # label real media
python eval/annotate.py video data/samples/my_clip.mp4 --every 5
python eval/run_experiments.py --config eval/experiments.yaml
```

The last command regenerates every table in `docs/RESULTS.md` and every plot
in `eval/out/` (about 10 minutes on an Apple M5; `--runs 1` for a quick check).
Leak frames, the count of frames in which any face is less than 90% covered,
is the headline metric: one such frame defeats the tool.

## A note on how private this actually is

Gaussian blur is the weakest option. We measured it (E13 in
`docs/RESULTS.md`): at the old default strength, a face recogniser matched 52
of 76 blurred faces to the right person out of 76 candidates. The defaults are
now stronger (blur kernel = face width, pixelation = 5 blocks across), and at
those settings no face was matched. Even so, **solid fill is the only mode
that destroys the information outright.** Use `fill` when it genuinely
matters. Lowering the voice pitch is a disguise, not anonymisation: it can be
shifted back. Mute is the safe choice.

FaceGuard also will not catch every face. Profile views, very small faces, heavy
motion blur and partial occlusion all cause misses. Always review the preview
before publishing.

## Project documents

Applications of AI (CSET381), team Pixel Guardians: Archit Gupta (S24CSEU1049)
and Avni Saini (S24CSEU1037).

| Document | File |
|---|---|
| Mini-project report (university template) | [`docs/FaceGuard_Mini_Project_Report.pdf`](docs/FaceGuard_Mini_Project_Report.pdf) |
| Technical report | [`docs/FaceGuard_Project_Report.pdf`](docs/FaceGuard_Project_Report.pdf) |
| Presentation | [`docs/FaceGuard_Presentation.pptx`](docs/FaceGuard_Presentation.pptx) |
| IEEE-format paper | [`docs/FaceGuard_IEEE_Paper.pdf`](docs/FaceGuard_IEEE_Paper.pdf) (LaTeX source in `docs/paper/`) |

## Dataset

The evaluation data is generated, not downloaded, so no identifiable media is
committed: `scripts/make_synthetic_clip.py` and `scripts/make_crossing_clip.py`
build the two test clips with exact per-frame ground truth, and
`scripts/fetch_samples.py` fetches the public OpenCV test photographs. The
ground-truth boxes for those photos are in `data/ground_truth.json`.

## Project layout

See `docs/ARCHITECTURE.md`.

## License

MIT (code). The YuNet model is also MIT-licensed (Copyright (c) 2020 Shiqi Yu),
see the OpenCV Zoo `models/face_detection_yunet/LICENSE`.
