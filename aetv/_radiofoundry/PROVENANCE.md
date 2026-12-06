# RadioFoundry DM32 update components

The application image and release manifest were built from RadioFoundry commit
`13976f6c9b8fb0a57c796cf5aaf6eebe57e16a66` with
`CONFIG_FM_SAMPLE_STREAM=y CONFIG_FM_RX_FILTER_BYPASS=y` and the pinned C-SKY toolchain.
These are the files used in the December 5 DM32 hardware test. The image excludes the AMBE codec.

The host modules come from `stub/stubtool.py` and `tools/rfoundry/rfoundry/` in the
[merged fork](https://github.com/plaingca/RadioFoundry/tree/ef39802e4ffa4e3f0c3cb071462f5ea8514b25f8).
The vendored stub tool uses package-relative imports. The generated board registry contains the DM32 entry.
The upstream MIT license and contributor credits accompany these files.
