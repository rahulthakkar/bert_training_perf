# BERT training on FinisTerrae III

For the [HPC Tools AI lab](TODO.md), this project trains BERT-Base on SQuAD 1.1 dataset and studies training performance: first on one A100, then across two nodes with two A100s each.

The single-GPU work is in [BASELINE](BASELINE/README.md). The four-GPU DDP and FSDP work is in [DISTRIBUTED](DISTRIBUTED/README.md).
