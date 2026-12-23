# 🎯 native-sparse-attention

![Paper](https://img.shields.io/badge/ACL%202025-best%20paper-F59E0B.svg)
![Type](https://img.shields.io/badge/type-learning%20notes-8B5CF6.svg)

![License](https://img.shields.io/badge/license-MIT-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange.svg)

<p align="center">
  <img src="assets/slides/02-paper.png" alt="The paper Native Sparse Attention by J. Yuan et al. (DeepSeek-AI, Peking and Washington University), best paper award at ACL 2025, which claims a sparse attention that is faster and as good as full attention" width="100%">
</p>

---

## 📝 Project Description

Attention reads every past token, so a context 8 times longer costs 64 times more scores. **[Native Sparse Attention](https://arxiv.org/abs/2502.11089)** (NSA, DeepSeek-AI and Peking University, best paper at ACL 2025) lets each query read about **5.6 k tokens instead of 65 k**, and the sparse model ends up **as good as or better than** full attention. The whole trick is in the word native: the sparsity is learned from pretraining, and it is built around the way a GPU reads memory. These notes follow the 13 minute talk I gave on the paper for the ALTEGRAD course at École polytechnique, and every picture below is one of its slides ([slides in PDF](docs/slides.pdf)).

---

## 📊 The bill

**Every LLM is built on self-attention, and its cost grows with the square of the context.**

![The revolution, the Transformer of 2017 replaced recurrence with self-attention, every LLM uses the same block, and long contexts of 64k tokens and more make it expensive](assets/slides/03-revolution.png)

![The problem, 8 times more context means 64 times more attention scores, and at 64k tokens attention is 70 to 80 percent of the decoding latency](assets/slides/04-attention-cost.png)

> **Long contexts are where it hurts.** Reasoning traces, codebases and agents all need 64 k tokens or more, exactly where attention dominates the bill.

---

## 💡 The idea

**Each query reads a small set of tokens chosen for it, and the model is sparse from pretraining.**

![NSA reads about 5.6k tokens per decoding step instead of 65,536 at 64k context, as the sum of compressed, selected and window tokens](assets/slides/05-tokens-read.png)

<details>
<summary>🧮 <b>Why the cost is not linear yet</b></summary>

The compression term `⌊(t − l) / d⌋` still grows with the context length `t`. So NSA does not make attention linear. It divides the full cost by 16 (the stride `d` between two compressed blocks), and the gain grows with the context.

</details>

---

## 🧱 What was wrong before

**Earlier sparse attention always paid for its speed somewhere, in quality, in GPU speed or in training cost.**

![Previous sparse methods, sparse only at inference loses quality, token level selection reads scattered memory, fixed patterns never see the middle of the context, and NSA is native, hierarchical and hardware aligned](assets/slides/06-previous-sparse.png)

<details>
<summary>📉 <b>Why sparse after training loses quality</b></summary>

A model trained dense never learned to rely on a few tokens. The top 20% of its attention scores only cover about 70% of the attention, so cutting the rest drops quality. And training stays as expensive as before, since the sparsity only arrives at inference.

</details>

---

## 🗺️ How it works

![NSA's recipe in three ingredients, hierarchical attention, a hardware aligned kernel, and native training](assets/slides/07-recipe.png)

**Hierarchical** branches decide what to read, a **hardware aligned** kernel reads it fast, and **native** training teaches the model where to look. The notes follow the three parts of the talk.

<p align="center">
  <img src="assets/slides/08-outline.png" alt="Outline, part 1 architecture with 3 sparse branches and a gate, part 2 hardware with a Triton kernel for sparsity, part 3 results on quality and speed" width="60%">
</p>

---

## 🧩 Part 1 · Architecture

<p align="center">
  <img src="assets/slides/09-part-architecture.png" alt="Part 1, Architecture, how does NSA work" width="60%">
</p>

**For each query, the past is read three ways at once, and a learned gate mixes the three views.**

![NSA overview, the past keys and values split into blocks feed three branches, compression, selection and sliding window, whose attention outputs are weighted by gates and summed](assets/slides/10-overview.png)

**Compression** gives a blurry view of everything, **selection** a sharp view of the few blocks that matter, and the **window** a sharp view of the last 512 tokens.

### 1️⃣ Compression

**Every block of 32 tokens becomes one key, so the query sees the whole context at low resolution.**

![Branch 1, compression, overlapping blocks of 32 keys with a stride of 16 go through a small MLP that outputs one key per block, so 64k tokens become about 4k keys](assets/slides/11-compression.png)

> **The scores are the real by-product.** They already say which blocks are interesting, so the next branch gets its choice almost for free.

### 2️⃣ Selection

**Keep the 16 best blocks of 64 tokens at full resolution, chosen with scores we already have.**

![Branch 2, selection in four steps, score the blocks with the compression scores, keep the top 16 plus the first and local ones, gather their 1,024 tokens, attend](assets/slides/12-selection.png)

<details>
<summary>👥 <b>Why the heads of a GQA group pick the same blocks</b></summary>

With grouped query attention, several query heads share one key head. NSA sums their scores and selects the same blocks for the whole group, so each block is loaded from memory **once** instead of once per head. This is what the kernel of part 2 relies on.

</details>

### 3️⃣ Sliding window

**The last 512 tokens get their own branch, so local patterns cannot steal the training signal.**

![Branch 3, the sliding window keeps the 512 last tokens, and the masks of the three branches show three complementary views of the same past](assets/slides/13-sliding-window.png)

> **Local patterns are the easiest to learn.** Mixed with the rest, the model would rely on them first and the two long range branches would never learn anything, so each branch even gets its own keys and values.

### 🎚️ The gate

**Each token decides how much it trusts each of the three views.**

![The gate, a small MLP and a sigmoid turn the token into three gates in 0 to 1 that weight the outputs of the three branches before they are summed](assets/slides/14-gate.png)

---

## 🔧 Part 2 · Hardware

<p align="center">
  <img src="assets/slides/15-part-hardware.png" alt="Part 2, hardware optimisations, a custom kernel in Triton" width="60%">
</p>

### 💾 GPU memory

**Fewer FLOPs is not enough, the data has to stay on the chip.**

![GPU memory hierarchy, a small fast SRAM against a big slow HBM, and kernel fusion, three kernels writing the t by t matrices to HBM against one fused FlashAttention kernel that never writes them](assets/slides/16-gpu-memory.png)

<details>
<summary>⚙️ <b>Compute bound against memory bound</b></summary>

Training and prefilling are limited by **compute**, so the win comes from fewer FLOPs. Decoding is limited by **memory traffic**, because the whole KV cache is read to produce a single token, so the win comes from fewer bytes loaded. NSA cuts both.

</details>

### ⚙️ The kernel

**Group the queries by GQA group, not by position.**

![NSA selection kernel, the heads of a GQA group are loaded once into SRAM, an inner loop streams each selected key and value block, and a Triton grid runs one program per position](assets/slides/17-kernel.png)

<details>
<summary>🔁 <b>What the kernel saves</b></summary>

FlashAttention loads consecutive queries because they share the same keys. With selection they do not, but the heads of one GQA group do. So each KV block is loaded once for the whole group, and the work stays balanced across the GPU. The compression and window branches reuse FlashAttention-2 as is.

</details>

---

## 📈 Part 3 · Results

<p align="center">
  <img src="assets/slides/18-part-results.png" alt="Part 3, results, why is NSA an important paper" width="60%">
</p>

### 🏆 Quality

**Same 27B model, same recipe, and NSA matches or beats full attention.**

![Quality, NSA beats full attention on general tasks, LongBench and AIME, beats every sparse baseline on LongBench, and finds the needle at every depth up to 64k](assets/slides/19-quality.png)

<details>
<summary>📝 <b>Where the numbers come from</b></summary>

Both models are a 27B mixture of experts (3B active) pretrained on 270B tokens with the same recipe. AIME is measured after fine-tuning both on math reasoning traces distilled from DeepSeek-R1, and NSA more than doubles the score with an 8 k generation budget. On LongBench, every sparse baseline gets the same token budget as NSA.

</details>

### ⚡ Speed

**Faster at every stage, and the longer the context, the bigger the gain.**

![Speed, 11.6 times faster decoding, 9 times faster forward and 6 times faster backward at 64k against FlashAttention-2, and the gain grows with the context length](assets/slides/20-speed.png)

<details>
<summary>📏 <b>How the speedups are measured</b></summary>

Forward and backward are timed with the Triton kernels on A100 GPUs, against FlashAttention-2. Decoding is memory bound, so its speedup is counted in tokens loaded per step (4× at 8 k, 6.4× at 16 k, 11.6× at 64 k).

</details>

---

## 🧠 NSA in five lines

![Conclusion, sparse is not worse, it is much faster, the recipe is native training, hierarchical design and a hardware kernel, and the compressed branch is still quadratic](assets/slides/21-conclusion.png)

1. **The cost is the square of the context**, and at 64 k tokens it dominates decoding.
2. **Sparse after training does not work.** The model has to learn to be sparse from pretraining.
3. **Coarse finds, fine reads.** Compression finds the useful blocks, selection reads them in full.
4. **Blocks, because GPUs.** An algorithm is only fast if its memory reads are contiguous.
5. **Sparse can be better.** Learning where to look seems to help the model focus.

<details>
<summary>⚠️ <b>Limits of NSA</b></summary>

The sparsity is decided inside each layer, with no sharing between layers. The kernel is written in Triton rather than hand-tuned CUDA. And the compression branch still grows with the square of the context, only divided by 16.

</details>

---

## 🔭 What came after

![What came after NSA, DSA in DeepSeek-V3.2 keeps the top 2,048 tokens picked by a tiny FP8 indexer, and Kimi Linear replaces most attention layers with a fixed size state](assets/slides/22-what-came-after.png)

**Either pick exactly the tokens that matter, or drop the quadratic cost altogether.** The second road is the one [transformer-alternatives](https://github.com/Thibault-GAREL/Transformer_alternative) follows.

---

<details>
<summary>📚 <b>My other learning notes</b></summary>

- [llm-harness](https://github.com/Thibault-GAREL/LLM_harness) (the agent loop that runs a trained model)
- [transformer-alternatives](https://github.com/Thibault-GAREL/Transformer_alternative) (what tries to replace attention once the KV cache stops fitting)
- [types-of-generative-models](https://github.com/Thibault-GAREL/Type_of_Generative_models) (how the six families of generative models learn to create new data)
- [discrete-diffusion-error-correction](https://github.com/Thibault-GAREL/On_the-Error-Correcting_Effects_of_Stochasticity_in_Discrete_Diffusion_project) (why random back and forth moves repair the errors of discrete diffusion)

</details>

---

## 📖 Inspiration / Sources

This project is a study of one paper, so the sources matter more than usual:

- [Native Sparse Attention, Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089) (Yuan et al., 2025), also in the [ACL 2025 Anthology](https://aclanthology.org/2025.acl-long.1126/) where it received the best paper award
- [FlashAttention, Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) (Dao et al., 2022), where the GPU memory numbers come from
- [FlashAttention-2, Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) (Dao, 2023), the baseline of every speedup above
- [GQA, Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) (Ainslie et al., 2023)
- [Triton](https://github.com/triton-lang/triton), the language the NSA kernels are written in
- [DeepSeek-V3.2, Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) (DeepSeek-AI, 2025), where DSA comes from
- [Kimi Linear, An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) (Moonshot AI, 2025)

Notes written by me 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
