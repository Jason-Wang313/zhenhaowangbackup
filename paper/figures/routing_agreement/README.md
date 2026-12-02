# Rain and haze routing figure

This figure illustrates two implementation tests in [the routing tests](../../../tests/test_final_eleven_route_router.py). Both cases keep the per-defect prediction at rain and haze. Changing the accepted whole-image label from rain and haze to rain alone prevents the router from calling both experts. The fallback condition is in [the routing implementation](../../../lowlight_restoration/final_eleven_route_router.py). The photographs illustrate visual cues and come from two separate contact sheets.

Run from this directory using Python 3.10 or later, Pillow, and ReportLab. Install PyMuPDF for the optional PNG preview. Supply licensed Comic Sans MS regular and bold files named 'comic.ttf' and 'comicbd.ttf' in the font directory.

    python render.py --archive /path/to/inspire-wam-research-2026-11-30.tar.gz --font-dir /path/to/fonts --output figure2.pdf --preview figure2.png

The renderer reads the following members from the local archive, verifies their SHA-256 digests, and crops them in memory. Coordinates are (left, top, right, bottom) in the source JPEG, using the top-left origin.

| Cue | Member under reports/qwen_multidegradation_real_sanity_inputs_v2 | Crop |
| --- | --- | --- |
| Rain | rain.jpg | (58, 1014, 497, 1183) |
| Haze | haze.jpg | (74, 97, 484, 255) |

To reuse prepared crops, pass '--crop-dir /path/to/crops' in place of '--archive'. The directory must contain rain_crop.png and haze_crop.png. The plotting code draws the tags, operation icons, paths, labels, and typography as vectors. Only the two input photographs are raster images.
