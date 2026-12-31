# Decode expert pool experiment

This directory preserves an opt-in lab overlay for a single Ascend 950PR
worker and the MXFP4 variant of DeepSeek-V4.1-Flash. The initial global
pool shares 1,920 resident slots and the first 384-row prefill buffer.
Sixteen scratch entries leave room for up to 2,288 cached experts.
The final layer reads its complete second buffer.

Run the CPU checks from this directory with `python -B test_pool.py`.
The operator experiment needs the matching CANN installation and
model integration. It has no effect on the installed package.
