# The Two-Arm Turán–Kubilius Spectrum for n(n+h): Precision-Matrix Trace Divergence and Spectral Convergence up to θ < 17/33

**Author:** Leonardo Arzeno ([ORCID 0009-0006-0536-4673](https://orcid.org/0009-0006-0536-4673))  
**Date:** December 25, 2026 (`v1.0.0`)  
**MSC 2020:** `Primary 11N37, 11K65; Secondary 11L05, 15B52`    
**Repository:** https://github.com/LeonardoArzeno/two-arm-turan-kubilius-spectrum  
**Zenodo DOI:** [10.5281/zenodo.25643569](https://doi.org/10.5281/zenodo.25643569) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643569.svg)](https://doi.org/10.5281/zenodo.25643569)

## Overview

Studies the normalized two-arm divisibility Gram matrix G^(2)(X, z) = D + Delta_same + Delta_cruz for prime indicators 1_{p | n(n+h)} (h >= 2 even, z = X^theta). Using Vaaler's approximation and Bettin–Chandee's trilinear Kloosterman-fraction bound, proves ||Delta_cruz||_2 -> 0, ||Delta_cruz||_F^2 ~ pi(z)^2/(2X), and precision-matrix trace divergence Tr((G^(2))^{-1} - G_same^{-1}) ~ pi(z)^2/(2X) throughout 1/2 < theta < 17/33, together with the antithetic-well variance law V(t) = (2 - t)(1 - 1/t) on (1, 2].

## Scope and Dependencies

Self-contained on published results: Kubilius (1983/1985), Hildebrand (1983), Elliott (1985), Lee (1992), Vaaler (1985), and Bettin–Chandee (Adv. Math. 328, 2018).

## Repository Contents & MD5 Checksums

| File | Size (bytes) | MD5 |
|---|---:|---|
| `paper/Artigo1_TwoArm_TuranKubilius_Spectrum.pdf` | 509,371 | `8BE9F2F830DFBB3BD425F249354448B7` |
| `paper/Artigo1_TwoArm_TuranKubilius_Spectrum.tex` | 45,114 | `B5E0F7DC3EC92064C18487C634356DD1` |
| `scripts/verify_artigo1_theorems.py` | 10,664 | `3C1E89E62D10F28361D1B9E1A570347A` |

## Reproducing Verification & PDF

```bash
python scripts/verify_artigo1_theorems.py
pdflatex -interaction=nonstopmode paper/Artigo1_TwoArm_TuranKubilius_Spectrum.tex
pdflatex -interaction=nonstopmode paper/Artigo1_TwoArm_TuranKubilius_Spectrum.tex
```

## License

Preprint and accompanying documentation are released under **CC BY 4.0**; verification scripts are released under **MIT**.
