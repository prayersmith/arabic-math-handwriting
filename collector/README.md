# Collector hardening

`validate.gs` is a drop-in validation + rate-limit layer for the Google Apps Script that receives samples.
It has not been deployed: the live script is not in this repository, so paste it in by hand and test with a few samples first.

Limits of this approach: a static page cannot hide its key, so a determined person can still send plausible fake samples.
Mitigations at training time: drop samples the model strongly disagrees with, quarantine writers whose samples are mostly outliers, and review per-writer statistics.
