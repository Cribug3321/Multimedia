# 地标图像检索：从 SIFT 到 DINOv2

《多媒体理论与技术》课程项目。在 ROxford5k（4,993 张图库图像）和 RParis6k（6,322 张）上，各使用 70 个官方查询，比较 DINOv2 ViT-S/14、OpenCLIP ViT-B/32 与 SIFT + VLAD。传统方法另比较对前 50 个候选进行 RANSAC 几何验证后的排名。

- **体验检索**：提交版已附牛津和巴黎的 DINOv2 特征。备齐所选图库的原图和标注后，在 Windows 下双击源码根目录的 `start_demo.cmd`。[Demo 使用说明](demo/README.md)
- **查看实验**：[原始指标 JSON](results/) · [牛津 Medium 的 E3 逐查询明细](figs/e3/roxford5k/medium/queries.csv)
- **复现实验**：若已准备好两个数据集和完整特征缓存，可直接跳到[生成 E1 主表](#e1)。首次运行请从环境和数据准备开始。

![DINOv2 在牛津图库上的查询图、相似度和前十个检索结果](demo/retrieval.webp)

**上传图片检索。** 在 ROxford5k 完整图库（4,993 张）中，用 DINOv2 ViT-S/14（518 px，CLS）检索 `all_souls_000063.jpg`。第一名是图库中的同一张照片，余弦相似度为 1.0000。

![上传建筑照片后返回的 Top-10 检索结果](demo/retrieval-upload.webp)

本次上传从服务端处理查询到产生排名耗时 81.1 ms，其中相似度计算和排序耗时 0.72 ms。左下角的 mAP 和 mP@10 来自 70 个官方查询的离线评测。

## Windows 快速启动（Quick Start）

提交版的 `cache/` 已附 8 个特征文件。**只想看检索效果时，任选牛津或巴黎，准备该图库的原图和官方标注即可。** 官方查询直接使用缓存特征，可在 CPU 上运行，无需下载模型权重。以下路径均相对于包含 `start_demo.cmd` 的 `源代码/`。

| 图库 | 演示页面可选的 DINOv2 配置 | 离线实验用的 OpenCLIP 配置 |
|---|---|---|
| 牛津 `roxford5k` | 完整图库：224 px CLS、518 px CLS、518 px GeM；小样本：518 px CLS | ViT-B/32 完整图库和小样本 |
| 巴黎 `rparis6k` | 完整图库：518 px CLS | ViT-B/32 完整图库 |

1. 在 Windows 上解压完整提交包，安装 **64 位 Python 3.12**。
2. 以巴黎为例，将整套图片放入 `rparis6k/jpg/`，将官方标注放入 `rparis6k/gnd_rparis6k.pkl`。演示牛津时，将这两条路径中的 `rparis6k` 换成 `roxford5k`。`raw/<图库名>/` 的旧布局同样可用；两处都有标注和 JPG 时优先读取 `raw/`。启动器不会自动下载图库。
3. 保留随附的 `cache/` 和 `results/`，双击 `start_demo.cmd`。首次运行会创建本地虚拟环境并联网安装基础依赖。在页面选择已备齐原图的图库、**518 px · CLS · 完整图库**和“官方查询图”，即可查看 Top-10、余弦分数、响应时间及离线评测指标。

两套图库对应的完整演示缓存分别是 `cache/roxford5k_dinos14_518_cls_full.npz` 和 `cache/rparis6k_dinos14_518_cls_full.npz`。同配置的 `results/*.json` 提供 Medium 和 Hard 指标。文件名含 `smoke` 的缓存仅用于小样本测试。OpenCLIP 缓存用于离线实验，当前页面仅列出 DINOv2 配置。

只准备一套图库时，可忽略另一套缺图片或标注的提示。上传自选照片需要额外的推理依赖和模型权重，见下方“上传自选照片”。

**排查问题。** 运行 `.\start_demo.cmd --check` 检查环境和文件是否存在，不安装依赖、不启动服务，也不验证全部图片与缓存内容。若旧环境失效，将 `.venv` 改名备份后重试。安装失败时检查网络及目录写入权限。启动后打开终端显示的地址，通常为 http://127.0.0.1:8501 ，按 Ctrl+C 停止。

### 换目录、换 Windows 电脑与课程提交

**现场演示。** 迁移时保留源码中已有的 `cache/` 和 `results/`，并在演示电脑上备齐所选图库的原图与标注。新电脑先装 64 位 Python 3.12，迁移时跳过 `.venv/` 和 `.venv-demo/`。双击启动器即可在新位置创建环境。若误带了不能运行的旧环境，启动器保留它，转而创建或复用 `.venv-demo/`；两个环境都损坏时请先改名备份其中一个再试。首次安装需要能访问依赖源。不要从压缩包预览窗口直接运行。

**上传自选照片。** 在新电脑的项目目录打开 PowerShell，运行以下命令。第一行复用已有可用的上传依赖；缺少时按 CPU 配置安装。需要 CUDA 的机器应按第 1 节配置。安装命令不会预下载模型；离线演示前，请联网用正式演示配置实际上传一次，并确认再次离线上传成功。

```powershell
.\start_demo.cmd --setup-upload
.\start_demo.cmd
```

**现场验收。** 选择完整图库和一张查询图，确认显示 10 张结果、各自的余弦分数、Medium/Hard 离线 mAP 和本次响应时间。再上传一张自选图片，核对结果会更新。`--check` 只检查启动环境与关键文件存在性，不验证每张图片、缓存内容或模型权重。缺数据时按本页准备，启动器不会自动下载图库。

**提交材料。** 按课程文件第 4、7 页，源码包保留 README 与截图、`run_eval.py`、原始结果 JSON 和运行日志；准备论文与 3–5 分钟运行录屏。不要把数据集、模型权重或本机虚拟环境打进提交包。可执行文件选交，使用本机浏览器即可演示，无需公网部署。启动页面用 `start_demo.cmd`；从已提取特征重算 E1 用下文 E1 小节的 `run_eval.py`。两套图库的 DINOv2 和 OpenCLIP 完整特征均已随附。重算完整 E1 还需两套数据集、`cache/sift/` 下的局部特征和 `cache/vlad/` 下的两档 VLAD 特征，详见 [E1 小节](#e1)。最终压缩包按“学号_姓名_多媒体大作业2026.zip”命名。

## 1. 准备环境

实验机使用 Windows、Python 3.12.5、i5-12400、RTX 5060 Ti 16 GB 和 32 GB 内存。以下命令均在包含 `baseline.py` 的项目根目录用 PowerShell 执行。已有可用的项目虚拟环境时，可直接复用。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r demo\requirements.txt
.\.venv\Scripts\python.exe -m pip install opencv-python==4.11.0.86
.\.venv\Scripts\python.exe -c "import torch, cv2; print(torch.__version__, cv2.__version__, torch.cuda.is_available())"
```

首次提取深度特征需要下载模型，最后一行应显示 CUDA 可用（`True`）。后续命令使用变量 `$py` 调用项目解释器。**每次新开 PowerShell 窗口**，先在项目根目录执行：

```powershell
$py = '.\.venv\Scripts\python.exe'
```

## 2. 准备数据并检查裁剪

将牛津图片包 `oxbuild_images.tgz` 和巴黎图片包 `paris_1.tgz`、`paris_2.tgz` 放到项目根目录。`prepare.py` 默认写入 `raw/`，并准备官方标注及评分代码。已有完整同级数据集时可跳过导入，直接执行下方的 `baseline.py check`。已有解压好的图片时，分别放在 `raw/roxford5k/jpg/` 和 `raw/rparis6k/jpg/`，执行对应的 `prepare.py` 命令时省略 `--archive` 和包名。

```powershell
& $py prepare.py --dataset roxford5k --archive .\oxbuild_images.tgz
& $py prepare.py --dataset rparis6k --archive .\paris_1.tgz .\paris_2.tgz
& $py baseline.py check --dataset roxford5k
& $py baseline.py check --dataset rparis6k
Invoke-Item .\figs\roxford5k\query_crop.jpg
```

两次检查都应显示 `Queries=70  Missing=0`。打开生成的图片可核对官方标注框和实际送入模型的裁剪区域。手工准备时，将 `gnd_<数据集名>.pkl` 放在所用的 `<数据集名>/` 或 `raw/<数据集名>/` 下，将官方 `evaluate.py` 放在 `third_party/revisitop/python/` 下。[官方标注](https://cmp.felk.cvut.cz/revisitop/) · [官方评分代码](https://github.com/filipradenovic/revisitop) · [牛津图片包镜像](https://academictorrents.com/details/4f49c36d9f768d21c947d71393cb39c32730a054)

## 3. 首次生成特征和结果

**深度方法。** 可先用 `& $py baseline.py smoke` 检查首个查询和固定的 100 张图库样本。正式实验按官方图库顺序提取特征，按查询框裁剪，归一化后进行余弦检索。以下循环为两个数据集生成完整缓存及评分 JSON：

```powershell
foreach ($ds in 'roxford5k', 'rparis6k') {
    & $py baseline.py full --dataset $ds --side 518 --pooling cls
    if ($LASTEXITCODE -ne 0) { throw "DINOv2 failed: $ds" }
    & $py run_openclip.py full --dataset $ds
    if ($LASTEXITCODE -ne 0) { throw "OpenCLIP failed: $ds" }
}
```

牛津的基线对照使用以下两条命令。与 518 px + CLS 比较时，第一条只改变输入分辨率，第二条只改变池化方式。GeM 对 patch 特征做幂均值聚合（`p=3`）。

```powershell
& $py baseline.py full --dataset roxford5k --side 224 --pooling cls
& $py baseline.py full --dataset roxford5k --side 518 --pooling gem
```

**传统方法。** 先缓存两个图库及查询的 SIFT，再用图库描述子训练两档共享词典（K=64、256）。最后生成 VLAD 向量、初始排名及 Top-50 几何重排结果。两种 K 分别对照开启和关闭 RANSAC，构成 E2 的四种配置。

```powershell
foreach ($ds in 'roxford5k', 'rparis6k') {
    & $py cache_sift.py --dataset $ds
    if ($LASTEXITCODE -ne 0) { throw "SIFT failed: $ds" }
}
& $py train_vocab.py
if ($LASTEXITCODE -ne 0) { throw "Vocabulary training failed" }
foreach ($ds in 'roxford5k', 'rparis6k') {
    foreach ($k in 64, 256) {
        & $py run_vlad.py --dataset $ds --k $k
        if ($LASTEXITCODE -ne 0) { throw "VLAD failed: $ds K=$k" }
        & $py run_ransac.py --dataset $ds --k $k
        if ($LASTEXITCODE -ne 0) { throw "RANSAC failed: $ds K=$k" }
    }
}
```

<a id="e1"></a>

## 4. 从已有缓存生成 E1 主表

在放有 `run_eval.py` 的本地项目根目录运行。先执行 `Test-Path .\run_eval.py`。若返回 `False`，将配套的 `run_eval.py` 放到与 `baseline.py` 同级的位置再继续。需要第 2 节的原图和官方标注、官方评分代码，以及第 3 节生成的完整 DINOv2、OpenCLIP、SIFT 和 VLAD 缓存。复评直接使用已有特征，重新计算排名和 Top-50 几何重排。

```powershell
New-Item -ItemType Directory -Force .\results | Out-Null
.\.venv\Scripts\python.exe -u .\run_eval.py 2>&1 | Tee-Object -FilePath .\results\E1_reproduce.log
if ($LASTEXITCODE -ne 0) { throw "E1 failed. See results/E1_reproduce.log" }
Import-Csv .\results\E1_main.csv | Group-Object dataset | Select-Object Name,Count
```

成功时终端显示 `Saved 12 rows`，牛津和巴黎各 6 行。表中给出 Medium / Hard 的 mAP、mP@10（百分数），全局向量维度、每图全局向量字节数及平均每查询耗时。字节数只计全局向量。总耗时（毫秒）为批量相似度计算与排序的每查询均摊时间，加上适用时的几何重排时间（含局部特征读取）。Demo 上传查询的计时还包括图像解码和特征提取。

## 5. 复查 E3 错例

```powershell
& $py review_retrieval.py --dataset roxford5k --protocol Medium
```

脚本用 DINOv2 与 OpenCLIP 的完整缓存生成同一查询的 Top-10 对比图，以及 `queries.csv` 和 `top10.csv`。输出在 `figs/e3/roxford5k/medium/`。可从 Q13、Q40、Q64 查看具体误检，再按两种模型各自的错误条目统计原因。Medium 将 easy 和 hard 都计为相关；Hard 仅将 hard 计为相关，easy 与 junk 均忽略。两种协议共用原始检索排序。

## 6. 选做 A：平均查询扩展（AQE）

使用第 3 节生成的 DINOv2 ViT-S/14（518 px，CLS）完整特征缓存。先用原始查询检索图库，再将查询向量与排名前 `k` 的图库向量等权相加，做 L2 归一化后重新检索整个图库。`k=0` 仅执行第一次检索，对应 E1 中的 DINOv2 基线。

在包含 `run_aqe.py` 和 `run_eval.py` 的项目根目录运行以下 PowerShell 命令，同时评测牛津和巴黎并保存日志。

```powershell
New-Item -ItemType Directory -Force .\results\option_a | Out-Null
.\.venv\Scripts\python.exe -u .\run_aqe.py --dataset both 2>&1 | Tee-Object -FilePath .\results\option_a\aqe_both.log
if ($LASTEXITCODE -ne 0) { throw "AQE failed. See results/option_a/aqe_both.log" }
```

成功时终端显示 `Saved 10 rows`。`results/option_a/` 下的 `aqe_both.csv` 和 `aqe_both.json` 记录两种协议的 mAP、mP@10、Hard mAP 增量、每查询额外耗时及总耗时。`aqe_both.log` 保存本次终端输出。

| 扩展图数 k | 牛津 Medium mAP (%) | 牛津 Hard mAP (%) | 巴黎 Medium mAP (%) | 巴黎 Hard mAP (%) |
|---:|---:|---:|---:|---:|
| 0 | 61.47 | 41.12 | 83.58 | 67.02 |
| 1 | 64.92 | 45.30 | 83.74 | 67.19 |
| 3 | 65.14 | 45.57 | 83.61 | 67.34 |
| 5 | 57.66 | 37.70 | 84.02 | 67.78 |
| 10 | 55.91 | 36.73 | 84.72 | 68.71 |

取 `k=3` 时，牛津和巴黎的 Hard mAP 分别比基线高 4.45 和 0.32 个百分点，每个查询额外耗时分别为 0.308 ms 和 0.400 ms。耗时按 CPU 批量处理 70 个已缓存的查询向量计算，重复 5 次取中位数，涵盖向量合并、归一化和第二次检索。增至 `k=10` 时，牛津 Hard mAP 降至 36.73%，巴黎升至 68.71%，为巴黎在本次五档设置中的最高值。