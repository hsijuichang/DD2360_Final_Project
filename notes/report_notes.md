# Report notes：FP16 記憶體線（Rex）

寫期末報告用的原始紀錄。只寫實際跑出來的數字；推測和待驗證的地方會標明。

---

## 實驗環境

| 項目 | 內容 |
|---|---|
| GPU | NVIDIA Tesla T4（Turing，sm_75，15 GB），透過 Google Colab |
| Driver / CUDA | Driver 580.82.07，CUDA 13.0（`nvidia-smi` 顯示） |
| T4 峰值記憶體頻寬 | 320 GB/s（規格值，當參考線） |
| 編譯 | `nvcc -O3 --use_fast_math -arch=sm_75 -lcublas -lcublasLt` |
| 計時方式 | llm.c 的 `benchmark_kernel`：每次計時前先清空 L2 cache，跑 1000 次取平均，用 CUDA event 計時 |
| 資料量 | B×T×C = 8×1024×768 = 6,291,456 個數字，輸入為 -1~1 的亂數 |
| 頻寬公式 | (讀 + 寫的總 byte 數) ÷ 時間；GELU 每個數字讀一次、寫一次 |
| 誤差基準 | CPU 上用 FP32 算出的 GELU（同一個公式） |

工作流程：程式碼在 Mac 上，`sync.sh` 用 rsync 推到 Colab VM，在 VM 上編譯、執行（Colab CLI + SSH）。

---

## 實驗 1：GELU forward（2026-12-29）

程式：`dev/cuda/gelu_forward_half2.cu`（從 llm.c 的 `dev/cuda/gelu_forward.cu` 改來）

### 比較的版本

| 版本 | 儲存型別 | 每個 thread 處理 | 每個 thread 一次讀 | 說明 |
|---|---|---|---|---|
| k1 FP32 | float（4 B） | 1 個數字 | 4 B | 原版 kernel 1，基準 |
| k2 FP32x4 | float（4 B） | 4 個數字 | 16 B | 原版 kernel 2（Packed128） |
| k1 BF16 | bfloat16（2 B） | 1 個數字 | 2 B | 原版 kernel 1 加 `#define ENABLE_BF16`（另外跑的） |
| k3 FP16 | half（2 B） | 1 個數字 | 2 B | 新寫，讀進來轉 float 算，再轉回 half |
| k4 half2 | half2（2×2 B） | 2 個數字 | 4 B | 新寫，計算方式同 k3，只差在打包讀取 |

所有 FP16 版本都是「half 儲存、float 計算」：tanh 用 float 算。四個版本共用同一個 `gelu_f()` 公式（CPU 參考答案也是）。

### 速度（各版本最佳 block size，正式數字：重構後的程式一次跑完 k1~k4）

| 版本 | 最佳 block | 時間 | 頻寬 | 佔峰值 | 相對 FP32 |
|---|---|---|---|---|---|
| k1 FP32 | 512 | 0.2080 ms | 242.0 GB/s | 76% | 1.00× |
| k2 FP32x4 | 32 | 0.2086 ms | 241.3 GB/s | 75% | 1.00× |
| k1 BF16 | 128 | 0.1323 ms | 190.2 GB/s | 59% | 1.57× |
| k3 FP16 | 256 | 0.1281 ms | 196.4 GB/s | 61% | 1.62× |
| k4 half2 | 256 | 0.1064 ms | 236.6 GB/s | 74% | **1.95×** |

BF16 那列是之前用原版檔案另外跑的（同一天、同型 GPU，不同 VM）。

### 各 block size 的時間（ms）

| block | k1 FP32 | k2 FP32x4 | k3 FP16 | k4 half2 | k1 BF16 |
|---|---|---|---|---|---|
| 32 | 0.3852 | **0.2086** | 0.2742 | 0.1485 | 0.3793 |
| 64 | 0.2097 | 0.2192 | 0.1344 | 0.1071 | 0.1376 |
| 128 | 0.2088 | 0.2194 | 0.1283 | 0.1065 | **0.1323** |
| 256 | 0.2082 | 0.2187 | **0.1281** | **0.1064** | 0.1326 |
| 512 | **0.2080** | 0.2166 | 0.1291 | 0.1065 | 0.1387 |
| 1024 | 0.2081 | 0.2154 | 0.1395 | 0.1067 | 0.1490 |

block 32（每個 block 只有一個 warp）對每個 thread 只做 1 個數字的版本特別慢；k2 每個 thread 做 4 個數字，反而在 block 32 最快。

第一次測量（重構前，k3/k4 只測 block 256）：k3 0.1260 ms / 199.7 GB/s，k4 0.1061 ms / 237.2 GB/s。和正式數字相差 2% 以內，可當作重複性的參考。

### 誤差（和 CPU FP32 參考答案比）

| 版本 | max_abs | max_rel | RMS |
|---|---|---|---|
| k1 FP32 | 2.146e-6 | 1.331e-5 | 5.625e-7 |
| k2 FP32x4 | 2.146e-6 | 1.331e-5 | 5.625e-7 |
| k3 FP16 | 5.019e-4 | 2.060e-2 | 9.806e-5 |
| k4 half2 | 5.019e-4 | 2.060e-2 | 9.806e-5 |

### 觀察與解釋

1. **GELU 是 memory-bound**：每個數字只做十幾次運算，時間主要花在搬資料。FP32 已經用到峰值的 76%。
2. **byte 數減半不保證快 2 倍**：k3（FP16，每個 thread 讀 2 B）只快 1.62×，頻寬從 242 掉到 196 GB/s。BF16 也一樣（190 GB/s）。
3. **打包讀取把頻寬拉回來**：k4 和 k3 計算完全相同，唯一差別是每個 thread 一次讀 4 B（half2）而不是 2 B。頻寬回到 237 GB/s，加速達 1.95×，接近理論上限 2×。
3b. **但 FP32 打包沒有幫助**：k2（每個 thread 讀 16 B）和 k1（4 B）幾乎一樣，都約 241~242 GB/s。看起來約 240 GB/s（峰值的 75%）是這種讀一次寫一次的 kernel 在 T4 上實際能到的上限；k1 FP32 已經到頂，所以再打包也沒空間。FP16 只有在每個 thread 讀 2 B 時沒到頂，打包才有用。（「240 GB/s 是實際上限」是推測，可用 ncu 或 cudaMemcpy 的頻寬做對照。）
   → 結論：FP16 的好處來自減少記憶體流量，但要配合向量化讀取（half2）才能拿到。
   → 推測（未驗證）：每個 thread 讀太少時，同時在路上的記憶體請求不夠多，填不滿頻寬。可用 ncu 看 memory throughput / 指令數確認。
4. **k4 和 k3 誤差完全相同**：打包讀取只影響速度，不影響精度。
5. **FP16 誤差約 5e-4 的來源**：GELU 輸出大多在 0.5~1 之間，這個範圍裡相鄰兩個 half 差 2⁻¹¹ ≈ 4.9e-4。資料經過兩次捨入（輸入存成 half、輸出存成 half），每次最多差半格，合計約 5e-4，和量到的 max_abs 一致。
6. **max_rel 2% 不代表不準**：GELU 在 x≈0 時輸出也≈0，小的絕對誤差除以很小的答案就會變大。判斷精度看 RMS（約 1e-4）和 max_abs。
7. **BF16 比 FP16 稍慢（190 vs 196 GB/s）**：推測是 T4（Turing）沒有原生 BF16 支援，轉換要多做事。未驗證。

### 可以用在報告的句子（草稿）

> FP16 halves the bytes moved, but with one 2-byte element per thread the GELU kernel only reaches 196 GB/s (1.62× over FP32). Packing two elements into a half2 per thread restores bandwidth to 237 GB/s, close to the 242 GB/s reached by the FP32 kernel, which itself does not improve with 16-byte vectorized loads (241 GB/s), giving a 1.95× speedup — near the 2× bound expected for a memory-bound kernel. Accuracy is unchanged by the packing (max abs error 5.0e-4, RMS 9.8e-5 vs. the FP32 reference), consistent with two half-precision roundings at a spacing of 2⁻¹¹.

---

## 實驗 2：residual forward（2026-12-29）

程式：`dev/cuda/residual_forward_half2.cu`（從 llm.c 的 `dev/cuda/residual_forward.cu` 改來）。`out = inp1 + inp2`，每個數字讀兩次、寫一次。

版本對應同 GELU：k1 FP32、k2 FP32x4（Packed128）、k3 FP16（轉 float 相加再轉回 half）、k4 half2（直接用 `__hadd2`，不轉 float）。

### 速度

| 版本 | 最佳 block | 時間 | 頻寬 | 佔峰值 | 相對 FP32 |
|---|---|---|---|---|---|
| k1 FP32 | 256 | 0.2975 ms | 253.8 GB/s | 79% | 1.00× |
| k2 FP32x4 | 32 | 0.3030 ms | 249.2 GB/s | 78% | 0.98× |
| k3 FP16 | 128 | 0.1581 ms | 238.8 GB/s | 75% | 1.88× |
| k4 half2 | 256 | 0.1513 ms | 249.5 GB/s | 78% | **1.97×** |

各 block size 的時間（ms）：

| block | k1 FP32 | k2 FP32x4 | k3 FP16 | k4 half2 |
|---|---|---|---|---|
| 32 | 0.4084 | **0.3030** | 0.2852 | 0.1626 |
| 64 | 0.2992 | 0.3159 | 0.1617 | 0.1517 |
| 128 | 0.2985 | 0.3156 | **0.1581** | 0.1518 |
| 256 | **0.2975** | 0.3160 | 0.1584 | **0.1513** |
| 512 | 0.2979 | 0.3158 | 0.1610 | 0.1516 |
| 1024 | 0.2986 | 0.3093 | 0.1626 | 0.1515 |

### 誤差

| 版本 | max_abs | max_rel | RMS |
|---|---|---|---|
| k1 / k2 FP32 | 0 | 0 | 0 |
| k3 FP16 | 9.755e-4 | 19.8 | 2.381e-4 |
| k4 half2 | 9.755e-4 | 19.8 | 2.381e-4 |

### 觀察與解釋

1. **FP32 誤差剛好是 0**：加法在 CPU 和 GPU 上都是 IEEE float 加法，`--use_fast_math` 不影響加法。（GELU 的 1e-6 來自 fast-math 的 tanh。）
2. **k3（float 相加再捨入）和 k4（`__hadd2` 直接用 half 相加）誤差完全相同**，和事前預測一致：兩個 half 的精確和用 float 一定表示得了，所以兩種做法都只在最後捨入一次。→ `__hadd2` 沒有精度代價。
3. **max_abs ≈ 9.8e-4 的來源**：和落在 [-2, 2]，在 [1, 2) 相鄰 half 差 2⁻¹⁰ ≈ 9.8e-4。三次捨入：兩個輸入存成 half（各最多 2⁻¹²≈2.4e-4），輸出存成 half（最多 2⁻¹¹≈4.9e-4），合計約 9.8e-4，和量到的一致。
4. **max_rel 19.8（1980%）是相消（cancellation）**：當 inp1 ≈ -inp2，正確答案接近 0，但輸入存成 half 的誤差（~1e-4）還在，相對誤差就爆掉。這不代表 kernel 錯，但提醒：residual stream 在 FP16 下，數值相近、相減的地方相對誤差會很大。端到端測試時要注意。
5. **和 GELU 不同，residual 的 k3 已經接近上限（239 GB/s，1.88×）**，half2 只再多 4%（→ 249 GB/s，1.97×）。可能的解釋（推測）：residual 每個 thread 有兩個輸入，k3 每個 thread 同時發出兩個 2 B 讀取，在路上的資料量和 GELU k4（一個 4 B 讀取）差不多。這和 GELU 的觀察一致：**每個 thread 在路上的 byte 數太少時頻寬吃不滿**。可用 ncu 驗證。
6. **FP32 的打包（k2）再次沒有幫助**（249 vs 254 GB/s）。這次 FP32 k1 到 254 GB/s，比 GELU 的 242 高，所以 T4 上這類 kernel 的實際上限大約在 240~255 GB/s（峰值的 75~80%）。

---

## 實驗 3：matmul forward，FP16 cuBLAS 對照組（2026-12-31）

程式：`dev/cuda/matmul_forward_fp16.cu`（從 llm.c 的 `dev/cuda/matmul_forward.cu` 改來），新增 kernel 5。`out = inp × Wᵀ + bias`。

### 設定

| 項目 | 內容 |
|---|---|
| 尺寸 | B=4、T=1024、C=768、OC=3072（MLP fc 層；B、T 和 `train_gpt2_fp32.cu` 預設相同） |
| 運算量 | 2 × B·T·C·OC ≈ 19.3 GFLOP |
| 編譯 | `nvcc -O3 --use_fast_math -Xcompiler -fopenmp -arch=sm_75 ... -lcublas -lcublasLt` |
| 計時 | 先暖機 250 次並 `cudaDeviceSynchronize()`，再用 `benchmark_kernel` 跑 100 次取平均（每次前清 L2） |
| 誤差基準 | CPU FP32 的 `matmul_forward_cpu`，用 `report_error` 比 |

### 比較的版本

| 版本 | 說明 |
|---|---|
| kernel4 FP32 | 原版手寫 kernel，CUDA cores。也是 `train_gpt2_fp32.cu` 裡 `matmul_forward` 用的那一個，所以是 baseline |
| kernel5 FP16 cuBLAS | `cublasGemmEx`：inp、weight 用 `CUDA_R_16F`，out 用 `CUDA_R_32F`，`CUBLAS_COMPUTE_32F`（Tensor Core，FP32 累加）；bias 另外用原版的 `add_bias` 加 |

kernel5 的 inp、weight 在第一次呼叫時用 GPU 上的 cast kernel（float → half）轉好，存在兩個 `static` 指標裡重複使用。所以**計時只含 GEMM 和 bias，不含轉換**。轉換成本要另外量。

### 速度（暖機 250 次後）

| 版本 | 時間 | TFLOP/s | 佔 T4 規格峰值 | 相對 FP32 |
|---|---|---|---|---|
| kernel4 FP32 | 5.30–5.32 ms | 3.64 | 約 45%（FP32 峰值約 8.1） | 1.00× |
| kernel5 FP16 cuBLAS | 1.22–1.23 ms | 15.8 | 約 24%（FP16 Tensor Core 峰值約 65） | **約 4.3×** |

範圍是四組 `sqrt_block_size`（4、8、16、32）的結果。kernel5 不使用 block size，四組應該一樣，可以當成重複性的參考。T4 峰值是規格值。

### 誤差（和 CPU FP32 比）

| 版本 | max_abs | max_rel | RMS |
|---|---|---|---|
| kernel4 FP32 | 4.005e-5 | 1.639 | 3.310e-6 |
| kernel5 FP16 cuBLAS | 1.307e-2 | 923 | 2.412e-3 |

### 觀察與解釋

1. **暖機很重要**。沒有暖機時，第一組計時明顯偏慢（kernel4 4×4：6.11 vs 5.21 ms；kernel5：1.62 vs 1.22 ms）。前面 CPU 算參考答案時 GPU 閒著，時脈會降下來。暖機 50 次（kernel4 約 0.25 s）對 kernel4 夠，但對 kernel5（50 次只有約 60 ms）不夠，前兩組還是 1.60、1.32 ms；改成 250 次後四組都持平。→ 暖機應該依時間算，不是依次數。
2. **kernel4 在 250 次暖機後比 50 次時慢約 2%**（5.31 vs 5.21 ms）。推測是較長的連續負載碰到 T4 的 70 W 功耗上限而降頻，也可能只是每次執行的差異。未驗證；報告前要多跑幾次取中位數。
3. **FP16 cuBLAS 只到 Tensor Core 規格峰值的約 24%**。65 TFLOP/s 是理論值，T4 受功耗和時脈限制，很難跑到。所以 15.8 TFLOP/s 是這張卡在這個尺寸下實際能拿到的上限，WMMA 預期落在 3.6 到 15.8 之間。（「實際上限」是推測，其他尺寸還沒量。）
4. **FP16 的 RMS 誤差大約是 FP32 的 730 倍**（2.4e-3 vs 3.3e-6），主要來自 inp、weight 存成 half 時的捨入；累加是 FP32。輸出的大小約為 9（768 個 [-1,1] 亂數乘積的和，標準差約 √(768/9) ≈ 9.2，這是估計，未實際量），所以 RMS 相對於輸出約 2.6e-4，和 FP16 的捨入精度同一個量級。
5. **max_rel（1.6、923）不能用**：有些輸出很接近 0，分母太小就會爆掉，和 GELU、residual 的情況一樣。報告用 max_abs、RMS，或改用「RMS 誤差 ÷ 輸出的 RMS」。
6. **已確認**：原版 `train_gpt2_fp32.cu` 的 forward `matmul_forward` 用手寫的 kernel4，backward 才用 `cublasSgemm`；T4 是 sm_75，TF32 會被關掉（`enable_tf32: 0`）。

---

## 待辦 / 待驗證

- [x] 用重構後的程式重跑 k1~k4 全部 block size，並補上 k2（12/29 完成）
- [ ] 量 T4 實際可達頻寬（例如 device-to-device cudaMemcpy），確認 ~240~255 GB/s 是不是上限
- [x] residual forward：FP32 / FP16 / half2，試 `__hadd2`（12/29 完成）
- [ ] 用 ncu 確認實際 DRAM bytes 和頻寬，驗證觀察 3、7 的推測
- [ ] 端到端：FP16 誤差經過 12 層 residual 累積後，對 loss 的影響（單一 kernel 的測試看不到）
- [x] FP16 cuBLAS 對照組（matmul kernel 5），加暖機和 report_error（12/31 完成）
- [ ] 量 float → half 轉換成本（cast kernel），和 GEMM 時間分開列
- [ ] matmul 的誤差加上「RMS 誤差 ÷ 輸出 RMS」，取代 max_rel
- [ ] matmul 計時多跑幾次取中位數；確認 kernel4 約 2% 的變慢是不是降頻
- [ ] 其他 GEMM 尺寸（QKV 2304、attn proj 768、MLP proj C=3072→768）
