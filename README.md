# 建筑检索第一轮实验（Windows PowerShell）

解压到普通文件夹，在包含 baseline.py 的文件夹地址栏输入 powershell 并回车。每行单独运行。Python 3.12 的 Windows 启动器可用 py -3.11 检查。

## 1. 环境

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0), (torch.ones(2,device='cuda')*2).tolist())"
```

最后应出现显卡名称和 [2.0, 2.0]。新终端也可直接用相同的相对路径调用项目解释器。

## 2. 数据

牛津原站已撤下图片链接。如果有课程提供的 oxbuild_images.tgz，直接使用。也可以从 Academic Torrents 的 Oxford Buildings dataset 条目选择该文件。把图片包放进与 baseline.py 同级的文件夹。

- 图片包目录 https://academictorrents.com/details/4f49c36d9f768d21c947d71393cb39c32730a054
- 官方新版标注 https://cmp.felk.cvut.cz/revisitop/
- 官方评分代码 https://github.com/filipradenovic/revisitop

```powershell
.\.venv\Scripts\python.exe prepare.py --archive .\oxbuild_images.tgz
.\.venv\Scripts\python.exe baseline.py check
Invoke-Item .\figs\roxford5k\query_crop.jpg
```

如果已有完整 JPG 文件夹，可以把 JPG 放入 raw/roxford5k/jpg/（可含子目录），再运行 prepare.py（不加 --archive）和 baseline.py check。官方下载受阻时可从官方标注页手工下载 Python dictionary 的 gnd_roxford5k.pkl 到 raw/roxford5k/，从官方仓库的 python/evaluate.py 页面点 Download raw file 保存到 third_party/revisitop/python/evaluate.py，然后重跑 prepare.py。纸质作业给出的旧原图地址可能已失效。

## 3. 小样本与正式实验

```powershell
.\.venv\Scripts\python.exe baseline.py smoke
Invoke-Item .\figs\roxford5k\roxford5k_dinos14_518_cls_smoke_top10.jpg
.\.venv\Scripts\python.exe baseline.py full 2>&1 | Tee-Object -FilePath .\oxford_full.log
Get-Content .\results\roxford5k_dinos14_518_cls_full.json
.\.venv\Scripts\python.exe baseline.py score
```

smoke 随机抽取固定的 100 张图库图片，第一个查询可能没有相关图片，仅用于检查推理、排序和拼图。full 使用全部标注图库和 70 个查询。缓存中的图库按 imlist 顺序写入，查询先按 bbx 裁剪。PNG/JPEG 的浏览顺序不能替代官方索引顺序。程序对长边缩放，两边就近取 14 的倍数，CLS 归一化后做余弦检索，使用官方 compute_map 输出百分数。计时仅统计 CPU 批量相似度计算及排序，论文中的单次交互延迟需另测。完整特征提取结束才写缓存，中途退出后需重新提取该配置。首次推理需要联网获取 facebook/dinov2-small。

## 4. 后续可复用的命令

```powershell
.\.venv\Scripts\python.exe baseline.py full --side 224
.\.venv\Scripts\python.exe baseline.py full --side 518 --pooling gem
```

做分辨率对照时固定池化，做池化对照时固定分辨率。GeM 在 patch token 各通道先截断到正数，再用 p=3 聚合。若已取得巴黎的 paris_1.tgz 和 paris_2.tgz，将两包放在项目根目录后运行：

```powershell
.\.venv\Scripts\python.exe prepare.py --dataset rparis6k --archive .\paris_1.tgz .\paris_2.tgz
.\.venv\Scripts\python.exe baseline.py check --dataset rparis6k
.\.venv\Scripts\python.exe baseline.py full --dataset rparis6k
```

本包覆盖首轮 DINOv2 实验。后续仍需完成图文模型对照、传统方法、E1–E3、交互演示、完整复现脚本、论文和录屏。记录 AI 辅助编程的模块和实际使用情况，成绩来自自己的正式运行。
