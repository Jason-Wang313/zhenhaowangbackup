# Fixed-expert analysis on the official five-task test

Reproduce the expert selection matrices (Figure 5) and the per-image changes in restoration quality (Figure 6) from the committed reports. Run with Python 3.10 or later and Matplotlib and NumPy installed.

    python render.py --repo /path/to/zhenhaowangbackup --output-dir ./figures

The inputs under 'reports/' are 'foundir_official_vlm_router_v4_route_plan_4x2_2026-11-05.json' and 'foundir_official_vlm_router_v4_terminal_4x2_2026-11-05.json'. The script checks all three arms against the route plan and joins the per-image scores by record ID. For a sparse checkout, it can read these tracked files from the local Git object store. Each figure is exported as a vector PDF and a PNG preview.

The two selectors share the same five fixed FLUX restoration experts. In Figure 5 a matrix row is the true degradation category and a column is the expert selected. Counts cover all 600 images. Color distinguishes correct and incorrect choices, with intensity based on each row's fraction. In Figure 6 the horizontal coordinate is conditional PSNR minus image-only PSNR. The vertical coordinate is image-only LPIPS minus conditional LPIPS. An unchanged selection must have exactly equal scores. All 554 such records are drawn as a single square at zero. The other 46 records retain their individual coordinates.
