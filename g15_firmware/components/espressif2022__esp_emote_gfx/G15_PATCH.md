# G15 compatibility patch

Based on Espressif's `espressif2022/esp_emote_gfx` 2.0.0,
commit `2af547bc736a00df2fc4010368477599f6757684`.
Upstream: https://github.com/espressif2022/esp_emote_gfx
The original Apache-2.0 license and source copyright notices are retained.
This local copy contains the build sources, headers, metadata and license;
upstream example assets, tests and documentation assets are not needed to build it.

`gfx_label_snap_timer_callback` prints three `int32_t` values with `%d` upstream.
With this ESP32-S3 toolchain, `int32_t` is `long int`, so `-Werror=format`
rejects that log statement. Include `<inttypes.h>` and use `PRId32` for all
three values. No graphics behavior or project-wide warning settings change.

The full build also exposed the same format mismatch for `uint32_t` area
indices in `gfx_refr.c`; use `PRIu32` for these values and the saved-pixel count.
`gfx_render.c` calls `memset` without including its declaration; add `<string.h>`.

`main/idf_component.yml` explicitly selects this local component so a component
download does not overwrite the fix. This is a third-party compatibility fix,
not a G15 graphics implementation.
