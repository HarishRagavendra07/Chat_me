# Mini GPT: interview notes

**How to use this:** cover the answers in section 5 and say them out loud. If you get stuck, go back to the idea in section 3.

| Step | Topic | Status |
|---|---|---|
| 1 | Data and tokenizer | Done |
| 2 | Attention | Done |
| 3 | Full GPT and training | Done |
| 4 | RoPE | Done |
| 5 | KV cache | Done |
| 6 | Time and memory plots | Done |

---

## 1. The project in 30 seconds

> "I built a small GPT in PyTorch and trained it on Shakespeare, one character at a time. I wrote the attention myself instead of using PyTorch's built-in version. It has 4 layers, 4 heads and about 0.8 million parameters. Validation loss went from about 2.48 for a bigram baseline to 1.69 for my GPT. Then I replaced learned positions with RoPE, which brought it to 1.64 with about 8,000 fewer parameters. I also added a KV cache, which made writing 512 characters 4.4 times faster, and measured attention's memory growing about 4 times whenever the text doubles."

### The whole flow

```
"shakesp"
   | encode               letters -> IDs
   | embedding            each ID -> 128 numbers
   | position             learned table, or RoPE inside attention
   | Block x 4            attention (collect clues) + MLP (think about them)
   | LayerNorm + Linear   128 numbers -> 65 scores
   | softmax              scores -> chances
next letter: "e"
```

### Which file does what

| File | Job |
|---|---|
| `data.py` | Tokenizer, train/validation split, batches |
| `attention.py` | `Head` (one head) and `MultiHead` |
| `rope.py` | Turns Q and K by position |
| `model.py` | `MLP`, `Block`, `GPT` |
| `train.py` | Training loop; add `--rope` to train with RoPE |
| `generate.py` | Writes new text, using the KV cache |
| `compare.py` | Tests all the models on the same text |
| `check_cache.py` | Checks that the cache doesn't change the answers |
| `benchmark.py` | Measures speed and memory, and draws the charts in `results/` |

---

## 2. Your real numbers

**Data:** 1,115,394 characters, 65 different ones. Train 1,003,854 / validation 111,540 (90/10).

**Settings:** embedding size 128, 4 heads, 4 layers, block size 64, batch size 32, AdamW, learning rate 0.001, about 2,000 steps.

| Model | Train loss | Validation loss | Parameters |
|---|---|---|---|
| Blind guessing, ln(65) | 4.17 | 4.17 | 0 |
| Bigram (sees 1 letter) | 2.46 | 2.48 | counts only |
| GPT, learned positions | 1.48 | 1.69 | 816,705 |
| **GPT, RoPE** | **1.43** | **1.64** | **808,513** |

**Always mention the limit:** each GPT was trained once, with one seed. RoPE was better on all 100 test batches, but I'd repeat it with more seeds before making a strong claim.

**KV cache speed** (`benchmark.py`, on my M1 Mac's CPU, median of 3 runs):

| Characters written | No cache | With cache | Speedup |
|---|---|---|---|
| 64 | 0.19 s | 0.11 s | 1.7x |
| 256 | 1.37 s | 0.47 s | 2.9x |
| 512 | 4.30 s | 0.98 s | **4.4x** |

**Growth of one attention head:**

| Characters | My time | Built-in time | My memory | Built-in memory |
|---|---|---|---|---|
| 1,024 | 1.19 ms | 0.47 ms | 5.8 MB | 0.7 MB |
| 2,048 | 7.12 ms | 1.43 ms | 22.0 MB | 1.3 MB |
| 4,096 | 31.88 ms | 5.00 ms | 86.0 MB | 2.6 MB |

Memory here means what PyTorch keeps after the forward pass to work out the gradients. Times change a little on each run. The speed tests use untrained models, because training doesn't affect speed.

---

## 3. The ideas

### Token
A piece of text with an ID number. Here, one character = one token, so `cat` = `[41, 39, 58]`. The IDs come from sorted order. They are **not random** and **never change**.
**Why:** models only work with numbers.

### Embedding
A table with one row of numbers per token. The ID picks the row.
**Where the numbers come from:** random at first, then training adjusts them.

### Train and validation split
Train = practice questions. Validation = new questions in the exam.

| Train loss | Validation loss | Meaning |
|---|---|---|
| Low | Low | Learned properly |
| Low | High or rising | **Overfitting**: memorising |
| High | High | **Underfitting**: hasn't learned enough |

### Self-attention
Each letter looks back at the earlier letters, and itself, and takes what is useful.

| Part | Simple meaning |
|---|---|
| **Q** (query) | What am I looking for? |
| **K** (key) | My name tag: what do I offer? |
| **V** (value) | The information I share |

```
attention = softmax(Q x K / sqrt(d)) x V
```

1. Q x K gives a **score** for each pair of letters.
2. Divide by sqrt(d) so the scores don't get too large.
3. **Causal mask:** later letters get minus infinity, which becomes 0%.
4. **Softmax** turns the scores into percentages that add up to 100%.
5. Use the percentages to mix the Values.

**Example:** scores 0.1 and 1.0 -> e^0.1 = 1.11 and e^1.0 = 2.72 -> 29% and 71%.

### Multi-head attention
Several heads look in different ways, then their results are joined and mixed. With 128 numbers and 4 heads, each head works with 32.
**Why:** one head has only one set of percentages, so it can focus in only one way at a time.

### MLP
Attention lets letters **share** information. The MLP lets each letter **think alone** about what it collected.
**My proof:** I wiped out the first letter. The MLP's result for the last letter didn't change, but the full Block's did.

### Residual connection: `x = x + ...`
Keep the old information and add the new. It gives gradients a direct path, so deep models are easier to train.

### LayerNorm
Keeps the numbers at a similar size, like a volume control, so training stays stable.

### Loss (cross-entropy)
The penalty for a guess is `-log(chance given to the right answer)`, averaged over all guesses. **Lower is better.** 100% sure and right = 0. Blind guessing among 65 = 4.17.

### Training loop
```
1. Guess     forward pass
2. Check     loss
3. Blame     loss.backward() works out the gradients
4. Improve   opt.step() nudges the numbers
```
`opt.zero_grad()` clears the old gradients. Without it, they add up across steps.

### Generating and temperature
Predict one letter, add it to the end, repeat. **Temperature** divides the scores before softmax: low = safer, high = more random.

### RoPE (rotary position embedding)
**Problem:** attention alone can't tell the two `s`s in `shakesp` apart. In my output, `p` gave both exactly the same percentage in every head.
**Fix:** turn Q and K by an angle that depends on position. The score then depends on **how far apart** two letters are.
**My proof:** position 3 looking at 1 and position 9 looking at 7 both scored 0.034. Position 9 looking at 1 scored -0.864.

| | Learned positions | RoPE |
|---|---|---|
| Tells the model | "I'm at position 57" | "We're 2 apart" |
| Extra parameters | One row per position | None |
| Past the maximum length | No row exists, so it fails | Can be calculated, but quality may drop |

Only Q and K are turned, not V: they decide **where to look**, while V is the information itself.

### KV cache
**Problem:** when writing, every new letter sends all the old letters through the model again.
**Fix:** save the K and V of old letters and work out only the new letter.
**Cost:** memory. It grows in a straight line with text length:
```
2 (K and V) x layers x tokens x embedding size x bytes per number
```
- **Prefill:** process the whole prompt once and fill the cache.
- **Decode:** write one token at a time using the cache.

**My proof:** `check_cache.py` compares the scores with and without the cache. The biggest difference was about 0.00001, which is only rounding.

**Two details that are easy to get wrong:**
- **Position:** the new letter goes in alone, so RoPE (or the position table) must be told its real position. Otherwise it thinks every letter is at position 0.
- **Full cache:** my model was trained on 64 characters. When the cache is full, `generate.py` starts a new one from the last 32.

**A limit of my version:** it joins the old and new K and V with `torch.cat`, which copies them every time. Real systems usually reserve the space in advance.

### Quadratic growth
Every token is compared with every other: T x T. **Double the text = 4 times the attention work.** The causal mask blocks about half the pairs, but it is still quadratic.

**My proof:** from 2,048 to 4,096 characters, my attention's memory went from 22 MB to 86 MB (3.9x) and its time from 7.1 ms to 31.9 ms (4.5x). PyTorch's built-in version only doubled its memory, but its time still grew 3.5x.

---

## 4. Shapes to know

B = batch, T = letters, C = embedding size, d = numbers per head.

| Thing | Shape | In my model |
|---|---|---|
| IDs going in | B, T | 32, 64 |
| After embedding | B, T, C | 32, 64, 128 |
| Q, K, V in one head | B, T, d | 32, 64, 32 |
| **Attention scores** | **B, T, T** | 32, 64, 64 |
| One head's output | B, T, d | 32, 64, 32 |
| After joining 4 heads | B, T, C | 32, 64, 128 |
| Final scores | B, T, vocab | 32, 64, 65 |

The **T, T** shape is where quadratic growth comes from.

---

## 5. Interview questions

**1. Explain self-attention.**
Each token makes a query, a key and a value. Its query is compared with the keys of itself and earlier tokens, scaled by sqrt(d), and passed through softmax to get weights. The weights mix the values.

**2. Why divide by sqrt(d)?**
With more numbers per key, dot products get larger. Large scores make softmax put nearly everything on one token, which leaves very small gradients. Dividing keeps the scores in a useful range.

**3. Why a causal mask?**
The model learns to predict the next token. If it could see later tokens, it would be cheating.

**4. Why more than one head?**
Each head can learn a different pattern. The heads split the embedding, so the total cost is about the same as one big head.

**5. What does the MLP do that attention doesn't?**
Attention moves information between tokens. The MLP processes each token by itself and adds non-linearity. Most of my model's parameters are in the MLPs.

**6. Why residual connections and LayerNorm?**
Residuals give gradients a direct path through deep models. LayerNorm keeps the numbers at a stable size. I apply it before attention and before the MLP, which is called **pre-norm**.

**7. Why does attention need position information?**
Without it, the same token gives the same key wherever it is, so identical letters get identical weights. I saw this in my own output.

**8. How does RoPE work, and why use it?**
It rotates pairs of numbers in Q and K by an angle based on position. The dot product then depends on relative distance. It adds no parameters, and in my test it reached a lower validation loss.

**9. Does RoPE give you unlimited context?**
No. It can calculate any position, but quality can drop beyond the lengths used in training.

**10. What is a KV cache, and what does it cost?**
It stores the keys and values of past tokens so they aren't recalculated for each new one. It costs memory that grows linearly with length. It is used for generation, not normal training. In my test it was 4.4 times faster at 512 characters, and the gain grew with length.

**11. Why isn't Q cached?**
A query is only used when its own token is looking. Old tokens have already looked, so only the newest token's query is needed. Old K and V are needed because new tokens still look at them.

**12. With a KV cache, is generation still quadratic?**
Each new token still looks at all the earlier ones, so one step grows linearly and the attention work over a whole text is still quadratic. The cache removes the repeated work.

**13. What does FlashAttention fix?**
It gives the same result without storing the full T x T table, so memory grows linearly and it runs faster. The amount of computation is still quadratic. I saw the same pattern with PyTorch's built-in attention on my CPU: 2.6 MB instead of 86 MB at 4,096 characters.

**14. How do you know your model learned something?**
I compared it with baselines on text it never trained on: blind guessing 4.17, bigram 2.48, GPT 1.69.

**15. Is your model overfitting?**
There is a gap: 1.48 train against 1.69 validation. The sign to watch for is validation loss rising while train loss keeps falling. Then I'd stop earlier, add dropout or use more data.

**16. What would you improve?**
More seeds, longer training, dropout, a BPE tokenizer, and computing all heads in one matrix operation instead of a Python loop.

**17. How do you know your KV cache is correct?**
I ran the same text with and without it and compared all the scores. They matched to within rounding. A cache should change the speed, not the answers.

**18. Why is the speedup small for short texts?**
There is little repeated work to save, and each step has a fixed cost. The longer the text, the more work the cache avoids.

---

## 6. Real bugs I hit

Useful for "Tell me about a bug you solved."

| Bug | Cause | Lesson |
|---|---|---|
| `MLP.__init__() missing ... 'n_head'` | I changed the wrong class | The line that crashes is often not the line that's wrong |
| `use_rope` wasn't passed from `Block` to `MultiHead` | One link in the chain was missing | **Silent bug.** It would have trained with no positions at all. Check that the setting is really on |
| Trained the normal model instead of RoPE | The code expected `--rope`, the command said `rope` | Print the settings at the start of a run |
| `No module named bigram` | The file didn't exist | Check the folder and the file name |
| `src refspec main does not match any` | Files were staged but not committed | `add` chooses, `commit` saves, `push` uploads |

**A strong story to tell:**
> "When I added RoPE, one class received the setting but didn't pass it on. Nothing would have crashed, but the model would have trained with no position information, and I could have wrongly decided RoPE was worse. Now I check that a setting is active in every layer before I train."

Be ready to say which bugs you fixed yourself and where you had help.

---

## 7. Easy to mix up

| Don't confuse | Difference |
|---|---|
| Token ID / embedding | A fixed label / learned numbers |
| Attention head / `self.head` in `GPT` | Looks at other letters / gives the 65 final scores |
| Parameters / hyperparameters | Learned in training / chosen by you, such as learning rate |
| Validation / test | Checked often while building / used once at the end |
| Block size / batch size | Letters per piece / pieces at once |
| Training / inference | Learning / using the trained model |

---

## 8. One-line revision

- **Token:** text as a number
- **Embedding:** the ID picks a row of learned numbers
- **Attention:** Q finds, K matches, V shares
- **Softmax:** scores to percentages
- **Causal mask:** no looking ahead
- **Multi-head:** several ways of looking
- **MLP:** each letter thinks alone
- **Residual:** keep the old, add the new
- **LayerNorm:** volume control
- **Loss:** how wrong the guesses were
- **RoPE:** turn Q and K, so the gap shows the distance
- **KV cache:** save old K and V, pay with memory
- **Quadratic:** double the text, 4 times the attention work
