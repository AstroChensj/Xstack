# Version History

## v1.1.6 (latest)

- Fixed a bootstrap error that predates and is independent of PR #8. Standard stacks reused the entire input background sample for every draw. Background counts, uncertainties, response normalization, exposure and per-source FITS rows now follow the drawn sample. Same-target stacks also resample their metadata and scaling headers. Recompute affected bootstrap products before using them for uncertainty estimates.
- Added Johannes Buchner's streaming runner and FITS checkpoints in [PR #8](https://github.com/AstroChensj/Xstack/pull/8).
- Aligned streaming background grouping with the standard runner and added checks for incomplete or oversized bootstrap streams. Restart older bootstrap checkpoints that lack the expected source count.

## v1.1.5

- README typo correction.
- Fixed NuSTAR response handling when the OGIP `TLMIN` channel keyword is stored as a string rather than an integer (thanks Jia-Lai Kang for pointing this out).
- Significantly accelerated response-matrix shifting while preserving bit-for-bit scientific results. Tests with real NuSTAR matrices also show a moderate reduction in peak RSS.
- Retained the previous shifting algorithm as the slower easier-to-understand `shift_matrix_reference` implementation for verification and benchmarking.

Download link is [here](https://github.com/AstroChensj/Xstack).


## Earlier Versions

### v1.1.3–v1.1.4

- Uploaded Xstack to Zenodo with software citation information. Version 1.1.4 added the standard `CITATION.cff` metadata file.
- Added `same_target` mode for stacking multiple exposures of one target in observed frame.
- Stacked FITS outputs now record command provenance in header `HISTORY` cards.

Download link is [here](https://github.com/AstroChensj/Xstack/releases/tag/v1.1.4).


### v1.1.2

- Major performance refactor for on-the-fly stacking, reducing peak RAM and total runtime.
- Significant bootstrap speedup (bootstrap runtime now close to a single-stack run in typical use).
- Reduced redundant I/O for faster processing throughput.
- Added `do_cache` mode to store/reuse per-source rest-frame intermediate files, improving rerun speed.
- Fixed `bkggrpflg` indexing in background-group handling.
- Miscellaneous maintenance and documentation updates, including read-the-docs integration.

Download link is [here](https://github.com/AstroChensj/Xstack/releases/tag/v1.1.2).


### v1.1.1

This release (v1.1.1) includes slight improvements to the code:

1) better treatment for extremely low data by properly assigning photon counts in each shift (individual count can be float; only round to integer for the final stacked spectrum) [Thanks Y. Zhang for helpful discussion];
2) fix stacking Swift-XRT / XMM MOS issues [Thanks S. Mondal for helpful discussion];
3) speed up initial file reading process;
4) input bkg files can be none now.

Download link is [here](https://github.com/AstroChensj/Xstack/releases/tag/v1.1.1).


### v1.1.0

Stacking extended sources is now supported, with methods inspired from Eq. 9 to Eq. 12 of [X. Zhang+2024](https://ui.adsabs.harvard.edu/abs/2024A%26A...691A.234Z/abstract). However, some slight differences are:

- Eq. 10, the bkg spectra are scaled not only by `REGAREA`, but additionally by the averaged exposure per pixel, which effectively results in an exactly same scaling formula as for the point sources (`BACKSCAL` * `EXPOSURE` * `AREASCAL`). Note, the averaged exposure = `BACKSCAL` / `REGAREA` * `EXPOSURE`.
- Eq. 11 and Eq. 12, the separate stacking of ARF and RMF are replaced by the stacking of RSP=ARF * RMF in one step.

Overall, for extended sources, the only difference is how the response weighting factors are computed under `FLX` mode.

Download link is [here](https://github.com/AstroChensj/Xstack/releases/tag/v1.1.0).


### v1.0.0

Public version used for X-ray spectral stacking, with method detailed in Appendix A of S. Chen, J. Buchner, T. Liu et al. 2025, A&A, *The average soft X-ray spectra of eROSITA active galactic nuclei*.

Download link is [here](https://github.com/AstroChensj/Xstack/releases/tag/v1.0.0).
