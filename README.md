# CNN vs. Spiking Neural Network for Radio Signals

**Can a brain-inspired spiking network (SNN) replace a normal neural network (CNN) for recognising radio signals, and what does it cost?**

A radio receiver often has to find out how a signal was modulated, for example as QPSK or 64QAM. I trained a CNN and an SNN with the same structure on 24 signal types and compared accuracy, estimated energy and speed.

**Author:** Chiranthan Gowda. *Technical report, not peer reviewed. Experiments: March to June 2026.*

## Results

Mean of three runs with different random seeds. Each run trains on 249,600 signals and tests on 62,400 others.

| | CNN | SNN (T=4) |
|---|---|---|
| Accuracy, all noise levels | **61.67 ± 0.06%** | 56.94 ± 1.07% |
| Accuracy, clear signals (10 dB or more) | **95.83 ± 0.04%** | 87.74 ± 2.20% |
| Estimated energy per signal | 792 µJ | **84 to 105 µJ** |
| Time per signal on a GPU | **137 µs** | 1,044 µs |
| Parameters | 1,271,656 | 1,271,672 |

![Accuracy at every noise level](figures/accuracy_by_noise.png)

### Where the SNN fails

For clear signals, 15 of 24 signal types lose less than 2 points. The loss comes from a few types: AM-SSB-WC, which is mostly confused with AM-SSB-SC, and signals with many close points such as 64QAM, 128QAM and 256QAM.

![Loss per signal type](figures/loss_by_signal_type.png)

### More timesteps

One run each, all with seed 42:

| Timesteps | Accuracy | Clear signals | Energy, simple estimate | Energy, careful estimate |
|---|---|---|---|---|
| T=2 | 56.45% | 87.11% | 48 µJ | 59 µJ |
| T=4 | 58.09% | 89.88% | 84 µJ | 105 µJ |
| T=6 | 58.45% | 90.58% | 126 µJ | 159 µJ |

The step from T=4 to T=6 is smaller than the variation between random seeds. The energy for T=4 uses the mean firing rate of three runs.

## How it works

1. **Data:** 500 signals per signal type and noise level from RadioML 2018.01A, 312,000 in total. 80% are for training and 20% for testing.
2. **CNN:** a residual network with 1D convolutions on the raw signal (I and Q).
3. **SNN:** the same structure, but its neurons send only 0 or 1 in each timestep. It starts with the weights of the CNN and is then trained for 20 more epochs.
4. **Energy:** the usual estimate for 45 nm chips, 4.6 pJ per multiplication with addition and 0.9 pJ per addition. The *simple* estimate counts every SNN operation as an addition. The *careful* estimate counts full multiplications for the layers whose input is not made of spikes.

The best training epoch was chosen by training accuracy, so the test signals were not used for that choice.

## Compared with published work

| Work on RadioML 2018.01A | Accuracy | Energy, simple estimate | Parameters |
|---|---|---|---|
| This SNN, T=4 | 56.9% | 84 µJ | 1.27 million |
| [EMRFormer](https://arxiv.org/abs/2606.24075), an SNN from 2026 | 62.85% | 26 µJ | 0.53 million |
| LSTM, reported in the same paper | 61.2% | 94 µJ | 0.3 million |
| [BacalhauNet](https://www.itu.int/dms_pub/itu-s/opb/jnl/S-JNL-VOL3.ISSUE2-2022-A22-PDF-E.pdf), a tiny CNN from 2022 | 56.24% | not reported | 0.01 million |

The training data and the training time differ, so this is only a rough comparison. It shows that newer SNNs are better, and that small normal networks are strong competitors.

## Limits

- The energy is an estimate, not a measurement on a chip. It ignores memory access, which [can remove the advantage of an SNN](https://arxiv.org/abs/2409.08290).
- There is no comparison with a smaller CNN or an 8-bit CNN of my own.
- T=2 and T=6 were trained only once.
- Only about 12% of the dataset is used, and there was no separate validation set.
- The training code here is for the main run (seed 42, T=4). For seeds 0 and 123, only the summary results were saved, not the test labels.

## Check the results yourself

```bash
pip install -r requirements.txt
python check_results.py
```

This recalculates the accuracy from the saved predictions of seed 42, computes all tables and draws the figures. It needs no GPU and no dataset.

To train the networks again, use `training/train_and_evaluate.py` in a Kaggle notebook with a GPU and the dataset `pinxau1000/radioml2018`.

## Files

```text
check_results.py                 checks all numbers and draws the figures
results/predictions_seed42.npz   predictions for 62,400 test signals
results/runs.json                results of all eight training runs
training/train_and_evaluate.py   training and evaluation (Kaggle)
```

## Data and help

The dataset is [RadioML 2018.01A](https://www.deepsig.ai/datasets/) by DeepSig Inc. (T. O'Shea, T. Roy, T. C. Clancy, *Over-the-Air Deep Learning Based Radio Signal Classification*, 2018), licensed under CC BY-NC-SA 4.0. It is not included here.

I ran the experiments on Colab and Kaggle GPUs.
