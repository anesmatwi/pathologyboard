#!/bin/bash

cd llama.cpp

python convert_hf_to_gguf.py /root/pathologycurator/workingdir/mistral_nemo_full_v2 --outfile ../mistral_nemo_resident_v2.gguf --outtype f16

./build/bin/llama-quantize ../mistral_nemo_resident_v2.gguf ../mistral_nemo_resident_q4_v2.gguf q4_k_m
