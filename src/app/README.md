# RidgeRevive — animated UI foundation

Native PySide6 desktop UI with English copy, light surfaces, navy navigation,
and exclusively synthetic vector branding. Imports never start QApplication.
No dependency, font or asset downloads are performed.

## Launch (Windows PowerShell)

```powershell
conda activate ridge-revive  # from the repository root
python -B -m src.app
```

With the dedicated environment already activated: `python -m src.app`.
`application.create_application()` explicitly creates or reuses QApplication;
`MainWindow()` constructs without showing itself. Startup fits the available
screen, subject to the 900 × 480 logical-pixel minimum.

## Design and structure

- `theme.py`: frozen color, type and layout tokens, shared QSS/palette, installed
  Segoe UI/Consolas fallbacks. The palette uses #F2F5F7 for the background,
  #E5EDF7 for secondary surfaces, #122644 for navigation, #2467F2 for primary
  actions, #FFFFFF for panels and primary-action text, and #172B49 for body text.
  Shared spacing, panel radii, console dimensions and right-column widths live
  alongside the color and type tokens. Ice-white material stops, inner light rims,
  shadow spread, contact opacity and reserved surface insets share frozen tokens.
- `text.py`: immutable English interface mappings, including actual shared
  DamageType and Severity labels. Source identifiers remain English.
- `motion.py`: one 33 ms timer and elapsed-time clock per window. Six-second
  logo loop; 7.2-second background phases. Smooth easing uses elapsed time rather
  than counting frames. Hiding/minimizing pauses the clock without a phase jump;
  closing stops it, and Qt ownership destroys the timer with its window.
- `widgets/fingerprint_geometry.py`: hand-authored oval ridge illustration with
  a gentle lean and a lower-left loop, inspired by the supplied visual reference.
  The navigation logo and static window icon share these vector curves.
- `widgets/animated_logo.py`: 65 cached curve prefixes and 5–7 cached fragments
  per ridge. Fragment timing has fixed offsets, varied durations and one or two
  pulses per six-second cycle. The irregular pattern repeats with a continuous
  wrap. Every cycle includes a 1.32-second complete-emblem hold. Cyan/violet
  interpolation creates blue intermediate hues. Reduced motion displays the
  complete emblem. QPainterPath.trimmed uses the installed PySide6 6.12 API.
- `widgets/animated_background.py`: two motifs per surface, staggered phases,
  fixed alternating edge positions, restrained rotations and opacity. Reusable
  backing surfaces and dirty edge regions limit screen updates. Static curved
  contour highlights are cached separately by size and device-pixel ratio.
  Opaque foreground cards and preview preserve the image drawing area.
- `widgets/navigation.py`: a material fingerprint hub opens a layered semicircular
  wheel with six annular section surfaces, light rims and shared depth tokens.
  Upright icons/captions and a blue selected outline/dot remain readable in both
  sizes. `wheel_geometry.py` supplies the same paths for painting, widget masks
  and hit testing, including noninteractive gaps. The 200 ms transition overlays
  the workspace while the image position stays fixed. Workspace/settings/about
  remain genuine destinations; future sections keep disabled lock badges.
  Selection, Escape or an outside click closes the wheel and restores hub focus.
  Tab/Shift+Tab cycle inside the open wheel; arrows skip unavailable sections;
  Enter/Space activate. Escape closes the wheel before exiting image focus mode.
  Reduced motion finishes transitions immediately, including focus placement.
  Closing sections stop accepting pointer input immediately.
- `widgets/viewport.py`: bounded asynchronous preview I/O, file drop, Ctrl+O,
  loading feedback and aspect-fit display. `viewport_frame.py` caches a sculpted
  organic exterior with layered light rims and the shared material/depth tokens.
  The source remains in an unmasked rectangular canvas, outside the frame and
  floating toolbar. The centered toolbar reserves its own row and stays visible
  with unavailable zoom controls when empty. MainWindow hosts the existing Open
  button in the application header throughout loading. The standalone panel
  retains its empty-canvas and panel-header action placement.
- `widgets/detail_view.py` shows an actual source-pixel crop in the upper-right
  detail card, with nearest-neighbour rendering and integer physical-pixel
  enlargement. Click the image, press D with viewport focus, or use the detail
  center action to choose a clamped 32 × 32 source region. Its marker follows
  the existing image transform through zoom/pan/comparison; the crop always uses
  the immutable original. Tiny images use their full bounds.
- `widgets/gauge.py` and `inspector.py` provide the lower-right analysis ledger
  with a value, track and explicit status for each metric. A missing result
  displays an em dash. `analysis_readout.py` validates actual IntegrationResult
  data before display; no score is computed or guessed by the panels. The reusable
  gauge also supports circular rendering.
- `widgets/primitives.py`, `icons.py`: reusable surfaces/text/actions and original
  vector icons. Each Card caches its gradient, layered shadow and light rim by
  size, device-pixel ratio, radius and surface kind. Style, palette and surface
  changes invalidate the cache. Shadow insets reserve space for child controls.
  The cached material is reused during child-content updates.
- `pages/command_center.py` places the image in the main column, source details
  and analysis on the right, and manual preparation in a full-width bottom
  console. `widgets/restoration_console.py` groups the six manual damage samples,
  severity, verification mask and action on one raised material surface.
  `widgets/damage_samples.py` paints deterministic synthetic line illustrations;
  it never reads source pixels. Samples use six columns on desktop and three in
  compact mode; mask, severity and action wrap into controlled rows. The page
  minimum-size constraint prevents a growing console from compressing the image
  toolbar into the canvas. Typed combo access restores actual enum members after
  Qt converts StrEnum values to QVariant strings.
  Focus mode expands the image area. Activity shows the latest operation's status.
- `pages/quality_page.py` shows before/after metrics, block heatmaps and the
  detected minutiae of the current result. `pages/matching_page.py` matches the
  original and the restored image against a user-supplied reference whose
  verified area is marked first (a new reference starts all unverified). Both
  run off the GUI thread; any change to the restoration, the reference, its
  mask or the algorithm retires earlier results instead of relabelling them.
  A dropdown selects Classical Matching or ML-Based Matching (Logistic
  Regression). The ML option loads the local `models/logistic.json` with
  `MLMatcher.load()`, passes it to `compare_matching()` and shows the
  `accepts()` decision per side (Match, No Match, Insufficient Data). A missing
  or unreadable model shows a warning and never starts a match.
  View Minutiae draws the shown comparison with
  `src.matching.minutiae_view.render_minutiae()` in a QRunnable, from the same
  probe, reference and matcher that produced the scores, and opens it in a
  dialog with PNG export. The drawing is display only; an input change
  discards it, including one still being drawn.
- `state.py` checks the public restoration, quality, classification adapter, feature
  extraction and matching APIs and supplies sanitized warnings. Automatic classification
  additionally requires PyTorch and `models/damage_classifier.pt`, checked at run time.
- Automatic / manual mode: the console header offers Automatic Detection and Manual
  Selection. Automatic Detection is the default when the classifier adapter, PyTorch
  and the checkpoint are present; otherwise Manual Selection starts with a visible
  reason. Opening an image runs `DamageClassifierService.classify` in a QRunnable
  (the model loads once, on the CPU) and fills damage type, severity, confidence,
  localization and the restoration method chosen by `select_strategy`. Changing the
  labels or painting a different damage mask marks the result "Changed by user" and
  the request is sent as MANUAL with the prediction recorded. A missing, invalid or
  failing model never produces labels: Automatic Detection then has no request and
  says to switch to Manual Selection. Every new image starts a new generation;
  classification and restoration results for an older image are discarded.
- The restoration page offers Original, Detected damage, Excluded regions, Restored,
  Before / after, Quality heatmap and Difference views. Detected damage shows only a
  real damage mask (or Person 5's damage heatmap of it); without localization it says
  so. The quality heatmap is labelled as a quality measurement.
- The matching page is gated by the pipeline's `matching_status`: unlocalized
  scratch/missing damage or a fully excluded result shows the blocked reason, and
  verified probe/reference coverage is shown with the scores.
- `main_window.py`, `application.py`, `__main__.py`: shell, settings/about panels,
  responsive layout, lifecycle and explicit `python -m src.app` entry point.
  The material header groups the fingerprint identity, current page, shared Open
  action and local-session indicator. Compact layouts hide supplementary text.
  Diagnostic and loading-error messages receive a full-width row. Windows retains
  its native title bar and window controls.

## Preview and integrity

The file dialog opens PNG/JPEG/BMP/TIFF through existing
`src.integration.load_grayscale`. A single QRunnable at a time performs header
preflight and decode outside the GUI thread; queued completion alone touches
widgets. The global Qt pool manages the short-lived task; Qt disconnects a
destroyed receiver. Closing never waits for a decode on the GUI thread.

Before decoding, file size must be nonzero and no more than 20 MiB, the original
header size no more than 8192 pixels per side and 16 million pixels in total.
Header/decode dimension disagreement is rejected. These are bounded local-file
preview guards, not a sandbox for hostile or concurrently replaced files.
Qt image formats not supported by the header reader are rejected safely.
All exceptions produce a visible failure message without local paths or pixels.
A failed load keeps the previous preview; the open action becomes available again.

The original grayscale data is immutable, its dimensions/coordinates unchanged.
Display scaling uses an exact floating-point aspect-fit rectangle and an explicit
display-to-source mapping. The preview toolbar provides zoom in/out, 1:1 and fit.
Mouse-wheel zoom anchors to the pointer within the image-edge pan limits.
Dragging pans an enlarged image. With keyboard focus on the preview, +/- zoom,
0 fits, 1 selects actual size, and arrow keys pan. Manual zoom spans 1–1600%.
Ctrl+Shift+F toggles a focused image view. Escape returns to the preparation and
analysis panels. The pixel readout uses zero-based source coordinates and the
original grayscale value under the pointer.
Fit mode follows window resizing and caps tiny-image enlargement at 1600%.
At 100%, one source pixel maps to one physical display pixel, accounting for
Windows device scaling. Smaller image axes stay centered, and panning clamps
larger axes to the visible image bounds. Rendering draws the visible source
rectangle from the existing immutable display image. Successful loading resets
the view to fit, while failed loading preserves the previous view state.
EXIF rotation is disabled by the existing integration
loader and header reader. No image, settings or analysis output is saved.
The initial exclusion mask is immutable and fully excluded: loading an image
never asserts verified regions. No RestorationRequest is constructed or run.

Comparison is unavailable until `viewport.set_restoration_result(result,
request=request)` receives an actual `RestorationResult` for the current source.
The binding checks original request identity, source equality and the immutable
exclusion contract. A caller with an `IntegrationResult` passes its `.restoration`
object. Passing arrays or booleans cannot enable comparison. The UI does not
manufacture a result or start restoration. “Restorasyon sonucu bekleniyor” remains
visible in both empty and source-loaded states. Once bound, the comparison button
shows original pixels on the left and restored pixels on the right using the same
target/source rectangles, zoom and pan. The pixel readout always samples the
original source. New successful loads clear comparison; failed loads retain the
previous source, result and zoom. `set_restoration_result(None)` clears a result.

Damage type and severity use actual shared enums. Clean permits only NONE;
damage permits MILD/MODERATE/SEVERE. Clean locks the severity control to NONE.
These are manual preparation selections, not classifier predictions. Normal
startup leaves mask editing and restoration disabled: importable APIs alone do
not connect an editor or worker. API status and the missing trained-model binding
are displayed separately; no model is loaded or inference run by this console.

`controls.bind_actions(mask_editor=..., restoration=...)` accepts real callables.
Mask editing requires a source and an editor binding. Restoration additionally
requires `controls.set_prepared_request(request)` for the current source, selected
DamageType/Severity and at least one verified pixel. Requests are supplied by the
owning integration workflow; the console does not create verification masks or
requests. A click forwards the exact prepared request to the bound handler.
Busy state disables actions and manual controls. Selection/source changes clear
preparation. Loading failures retain it; successful new loads clear it. Zoom/pan
does not replace the source or invalidate preparation. A future worker manages
its operation state with `controls.set_busy(...)` and delivers its actual result
through the viewport binding described above.
All three analytics values remain None until an actual result is bound.
PSNR/SSIM and confidence scores are absent; matching results live on the
Matching page.

`command_center.set_integration_result(result, request=request)` binds a real
`IntegrationResult` to comparison and the analysis ledger together. The original
request identity, current source, immutable/aligned masks, mask-derived coverage,
analysis subset and quality footprint support are checked before committing UI
state. Invalid results preserve the previous display. Quality requires an available,
scored report; unavailable quality stays an em dash with an explanation. Real zero
coverage stays zero, distinct from a missing result. Passing None clears analysis
and comparison while retaining source detail. A restoration-only replacement
clears previous analysis. A successful new source recenters detail and clears
results; loading/failure retains the previous source/crop/result with explicit
status. Fixed status space prevents copy changes from moving the image.

Worker bindings must use the audited `create_request`, `IntegrationPipeline.run`
and `IntegrationResult` contracts, preserving all mandatory mask safeguards:

| Indicator | Real source |
| --- | --- |
| quality_score | result.quality.after.score, when available |
| matching_coverage | 100 × result.coverage, when eligibility is available |
| analysis_coverage | 100 × result.analysis_coverage, when analysis is available |

## Accessibility, motion and limitations

Reduced motion is functional from header and settings, synchronized per session.
It stops all continuous decorative ticks and renders complete static motifs.
It is not persisted to disk. Text uses installed fonts, keyboard focus, accessible
control names, plain-text labels, and explicit unavailable states.

Phase 7 refines the six-second fingerprint loop with deterministic, asymmetric
fragment attack, hold and release intervals. Every cycle holds the complete
emblem from 3.12 to 4.44 seconds. Cached curve fragments share the existing 33 ms
MotionClock. Window hiding and minimization pause its elapsed phase, and reduced
motion displays the complete static emblem. Resuming continues the accumulated
phase.

Sapphire menu selection uses white icons and upright captions with an inset
keyboard-focus outline. Sections accept keyboard activation after their opening
transition becomes interactive. Damage tiles have distinct hover, pressed,
selection, focus and disabled treatments. The selected tile retains a small
position marker during busy state. Toolbar and action icons provide explicit Qt
normal, active, selected and disabled variants with shared stroke weight.
The Open action shows an hourglass, busy label and wait cursor during decoding,
then restores its previous icon and accessible name on completion. The console
shows its operation-in-progress label while its actual busy gate is active.
Phase 7 regressions are included in the Phase 9 verification below.

Desktop target is 1440 × 900. The closed wheel occupies 76 logical pixels.
The wheel overlays 320 pixels, or 264 below the 1180-pixel compact breakpoint.
Below the compact breakpoint, the image spans the workspace width. The console
follows it, then source detail and analysis form a side-by-side row. Wider windows
place source detail and analysis in the right column. Reflow moves the existing
widgets and retains their source, detail region, request and result bindings.
The compact gallery uses three columns and its actions share a single row.
The image keeps a 260-pixel minimum canvas height and fixed two-line status space.
Shorter windows use vertical scrolling with a 12-pixel scrollbar target.
The supported minimum is 900 × 480 logical pixels. Native dialogs follow Windows
language.

Tab order follows the visible layout. The selected damage tile supplies the
gallery's single Tab stop, and arrow keys move by actual grid rows and columns.
The equivalent enum dropdown supports mouse and programmatic selection. Keyboard
focus reveals controls inside the current page's scroll area. Resizing queues a
coalesced reveal for a control that retains focus after reflow. The image has an
exterior focus outline and a description of its keyboard controls. Toolbar names
are concise, with longer instructions in accessible descriptions. Analysis
descriptions include both the real value or unavailable state and its reason.
Phase 8 regressions are included in the Phase 9 verification below.
Restoration, mask editing, automatic damage classification (needs PyTorch and a
trained checkpoint), quality, feature extraction, matching and PDF export are
connected. Persistent preferences are future work.

Phase 3 details, changed files and native screenshot locations are recorded in
[`docs/design-phase-3.md`](../../docs/design-phase-3.md). Reproduce the four native
Qt screenshots with `python -B scripts/capture_navigation.py` from the repository
root. Captures use Windows `QScreen.grabWindow`, the actual display scaling and
the available desktop size; artifacts stay in ignored `outputs/phase3/`.

Phase 4 details are in [`docs/design-phase-4.md`](../../docs/design-phase-4.md).
`python -B scripts/capture_viewport.py` captures native empty, loaded, focus and
compact states to ignored `outputs/phase4/`, loading a synthetic calibration PNG
through the existing asynchronous loader. No biometric sample or restoration
result is simulated in these screenshots.

Phase 5 details are in [`docs/design-phase-5.md`](../../docs/design-phase-5.md).
`python -B scripts/capture_console.py` records desktop, clean/NONE and compact
native Qt states to ignored `outputs/phase5/`. Sources and sample textures are
synthetic; missing editor/model/worker bindings remain visible in the captures.

Phase 6 details are in [`docs/design-phase-6.md`](../../docs/design-phase-6.md).
`python -B scripts/capture_inspector.py` captures native empty, source/pending,
actual-result and compact states in ignored `outputs/phase6/`. The result capture
runs the actual IntegrationPipeline on a synthetic calibration source with an
explicitly supplied verified-interior mask; ordinary image loading still excludes
every pixel until a real preparation workflow supplies verification.

## Verification

Phase 9 used the existing `ridge-revive` Conda environment with Python 3.11.18.
The full discovery run executed 556 tests in 92.511 seconds. It recorded 555
passes and one `PermissionError: [WinError 5]` while the restricted execution
environment denied temporary hard-link creation. The affected
`test_hard_link_alias_cannot_overwrite_source` passed when rerun individually
with normal Windows permissions. All 556 distinct cases therefore have a passing
result across those runs.

All 140 UI tests also passed at `QT_SCALE_FACTOR=1.5` in 28.366 seconds through
`conda.exe run -n ridge-revive`. The restricted runner initially produced
`The system cannot execute the specified program.` for `conda.bat` and an invalid
system-DLL relocation error for `conda.exe`. Normal Windows execution successfully
launched Conda. The initial full suite used the verified environment's Python
executable directly.

`python -m pip check` reported `No broken requirements found.` The experiment
CLI test emitted OpenCV's unsupported-depth/CV_8U conversion warning and passed.
Qt interaction coverage uses the offscreen platform. The application and test
source files retained their pre-verification content.

```powershell
conda run -n ridge-revive python -B -m unittest discover -s tests -p 'test_app*.py' -v
conda run -n ridge-revive python -B -m unittest discover -s tests -v
conda run -n ridge-revive python -m pip check
git diff --check
```

UI tests use Qt offscreen and synthetic gradient fixtures. They verify original
pixels/coordinates and conservative masks, genuine unavailable values, bounded
nonblocking I/O, lifecycle cleanup, reduced motion, navigation, resizing and
150% scaling. The original 329 committed tests are unchanged. Development
screenshots and synthetic visual fixtures belong outside the repository.
