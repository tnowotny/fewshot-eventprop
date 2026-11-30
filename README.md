# fewshot-eventprop
Few-shot learning on the Omniglot benchmark with a ConvNet4 architecture trained with Eventprop in mlGeNN. 

This repository contains the code used for the research in the paper "Few-shot learning in sparse-spiking SNNs with Eventprop", Thomas Nowotny, Asil Karatas, Khurshida Patullayeva, Lyazzat Atymtayeva, and James C. Knight, submitted to NICE 2027.

```latency_omniglot_conv4.py``` was used for the pretraining. If to be used with signed input neurons, this needs the "binary_spikes" branch of mlGeNN (https://github.com/genn-team/ml_genn/tree/binary_spikes).

The ```few_shot_conv4_xxx.py``` scripts were then used to assess different variations of few-shot learning based on the pretraining.

Results and checkpoints of the trained networks are available separately on the University of Sussex Figshare repository.

The ```plot_scan_0_0b.py``` script produces the colormap underlying Figure 2. The remaining figures can be reproduced using ```plot_fewshot_results.py```.


