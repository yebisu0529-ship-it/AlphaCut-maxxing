# Contributors

Thank you to everyone who has tested, reported issues, and contributed fixes to AlphaCut-maxxing.

- [@penta2himajin](https://github.com/penta2himajin) (Kenya Nara) verified the engine on Apple Silicon M3 Pro hardware, fixed the CoreML `selected-head` weight rank (#3, #5), and added `AutoDevicePolicy::PreferCPU` for macOS CPU sessions (#4, #6).
- [@Tamanekokko](https://github.com/Tamanekokko) (TamaneKanna) reported the missing `sync_all()` durability step in `settings.rs` (#7) and the non-numeric Windows SDK version sort order in `build.rs` (#8).
- [@TKY-27](https://github.com/TKY-27) (Ana) eliminated the extra full-resolution RGB allocation and copy during RGB8 and RGBA8 preprocessing while keeping model inputs bit-for-bit identical (#9), reused horizontally interpolated mask rows during vertical mask upscaling (#10), and added MCP `reuse_mask` support to skip redundant inference when re-adjusting cutout strength (#11).
