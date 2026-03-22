# Phase-Aware Bias Correction for All-Sky IR Radiances

This repository contains the Python implementation of the **Phase-Aware Bias Correction** method, as described in the manuscript: 
> *“Improving Heavy Precipitation Forecasts via Phase-Aware Bias Correction of All-Sky Infrared Radiances Using Cloud-Top Temperature” (Submitted to JAMES)*

## Key Features
- Phase-Aware Logic: Differentiates between cloud formation and cloud property errors using Cloud-Top Temperature (CTT).
- LOWESS Smoothing: Uses Locally Weighted Scatterplot Smoothing to estimate and correct systematic biases in All-Sky IR radiances.
- Multi-Source Integration: Combines WRF model outputs with Himawari-8 and GK-2A satellite data.