# Climate / RemoteSensingCO2Estimation

This workspace contains a reproduction-oriented implementation of the paper **“Physics-Guided Multitask Learning for Estimating Power Generation and CO2 Emissions From Satellite Imagery” (IEEE TGRS, 2023)**, using a multitask CNN that operates on Sentinel-2 imagery.

## License / attribution note

Code in this repository is licensed under **GPL-3.0** (see LICENSE). This is required because `RemoteSensingCO2Estimation/models/model_multitask.py` includes U-Net components adapted/derived from the Milesial PyTorch-UNet repository (GPLv3).

Third-party attribution details are collected in THIRD_PARTY_NOTICES.md.

Important:
- The dataset (`climate-data/`) is intentionally not published as part of the GitHub repository.
- The paper PDF/text copy in this workspace is intentionally not published as part of the GitHub repository.
