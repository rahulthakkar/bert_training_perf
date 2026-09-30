# Lab AI - HPC Tools

The purpose of this task is to practice the acceleration of the training of a Deep Learning (DL) model written in Pytorch.

Key practical aspects of the task:

- This task can be done individually or in pairs.
- The codes have to work in a venv environment like the one provided in the subject.
- The BASELINE must be tested in one Nvidia A100. The distributed version must be tested in 2 nodes with 2 Nvidia A100 GPUs each.
- The deliverables have to be submitted by the deadline in a GitHub repository with one folder and one tagged commit per deliverable:
  - Deliverable 1:
    - Tag: BASELINE
    - Folder name: BASELINE
  - Deliverable 2:
    - Tag: DISTRIBUTED
    - Folder name: DISTRIBUTED
- Each commit must contain:
  - The Python scripts and the bash and SLURM scripts for the execution.
  - A [README.md](http://readme.md/) file containing
    - An explanation of the key contents of the previous files
    - The reporting of the times and/or the profiling outputs
    - Anyother thing that you would like to comment or clarify about your work

### Deliverable 1: BASELINE - Baseline implementation (Due 30th september 2026)

Using BERT-Base model ([https://huggingface.co/google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)) and SQUAD dataset ([https://rajpurkar.github.io/SQuAD-explorer/](https://rajpurkar.github.io/SQuAD-explorer/)), you have to select an implementation in Pytorch for its training using a single GPU. This implementation will be called in the following the BASELINE implementation. In order to generate this implementation you can search for one on the Internet, as the ability to generate such an implementation from scratch is probably beyond your expertise.

You have to measure the training time for that code using one single GPU. If the time is too small (less than one minute), maybe you can add more epochs to the training or look for a larger data set or more sophisticated model architecture.

If you are able to provide a profiling of the training using Tensorboard or any other tool, that will be a plus in your work.

The link to your repository must be submitted by email to [diego.andrade@udc.es](mailto:diego.andrade@udc.es) with the subject “HPC Tool AI Lab Deliverable”.

### Deliverable 2: DISTRIBUTED - Distributed implementation (Due 31st october 2026)

After that, you need to parallelize that code using the native support for Distributed Training in Pytorch or Lightning. The distributed training tool (native or Lightning) and the strategy (DP, DDP, Zero, FSDP) for work distribution depend on you. You can actually experience several if you feel like it.

Once you have the implementation, you have to test it and measure execution times as you did with the BASELINE. Report just times or the output of a profiling time as you did before.

The link to your repository must be submitted by email to [diego.andrade@udc.es](mailto:diego.andrade@udc.es) with the subject “HPC Tool AI Lab Deliverable”.
