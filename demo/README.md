# 地标图像检索 Demo

从项目根目录运行 DINOv2 图像检索界面。选择一个官方查询或上传建筑照片，页面将展示图库中最相似的十张图片、文件名和余弦相似度。[返回项目首页与复现步骤](../README.md)

课堂项目环境为 Windows、Python 3.12、PyTorch 2.8、i5-12400、RTX 5060 Ti（16 GB）、32 GB 内存。只运行官方查询时，特征检索在 CPU 上完成。

## Windows PowerShell 启动

牛津和巴黎均已附 518 px、CLS 完整特征缓存和配套评测 JSON。按[项目首页](../README.md)备齐所选图库的原图与官方标注后，即可用 CPU 运行官方查询，无需重新提取特征。双击 `start_demo.cmd` 可创建或复用 `.venv` 并检查基础依赖。运行 `.\start_demo.cmd --check` 可只检查、不安装。已有虚拟环境时也可在根目录执行以下命令。

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt -r .\demo\requirements.txt
.\.venv\Scripts\python.exe -m streamlit run .\retrieval_demo.py --server.address 127.0.0.1
```

在浏览器中打开终端打印的本机地址，通常是 http://127.0.0.1:8501 。按 Ctrl+C 结束服务。再次使用只需执行第二行。选择官方查询可直接读取已缓存的特征。上传图片需要本机已缓存或可下载与图库相同版本的 facebook/dinov2-small 权重，支持 CUDA 和 CPU。

## 操作

1. 在“图库与特征配置”中选择完整图库。页面默认优先选用已有的 ROxford5k、518 px、CLS 完整缓存，也可选择巴黎 518 px CLS，或牛津 224 px CLS、518 px GeM。仅准备巴黎原图时，请在下拉框切换至 RParis6k。OpenCLIP 缓存供离线实验使用。
2. 选择“官方查询图”，可在下拉列表中选择 Q13、Q40 或 Q64，调出与 E3 分析相同编号的建筑。页面显示官方标注框裁剪后的查询图、原始排名前十的图片、图库文件名和余弦相似度。
3. 在 Medium 和 Hard 之间切换。Medium 将 easy 和 hard 计为相关；Hard 只将 hard 计为相关，并将 easy 划入忽略项。两种协议都忽略 junk。切换协议只改变结果的相关性标签；标为“忽略”的图片仍显示在原始前十中，官方评分时跳过。
4. 选择“上传图片”，上传一张 JPG、PNG 或 WebP 建筑图，可预先裁剪到想找的地标。程序按当前配置实时提取查询特征，在同一图库中重新检索。
5. 左侧 mAP、mP@10 取自相同配置的官方评测 JSON，表示整套查询的离线成绩。右侧响应时间按本次查询实测。官方查询直接读取查询向量，上传查询包含图像解码和模型推理，首次上传还包含模型加载。缩略图生成、浏览器排版和传输不计入响应时间。

## 已有结果如何接入

以默认 ROxford5k、518 px、CLS 为例，项目应有以下输入。`roxford5k/` 可以与 `start_demo.cmd` 同级，也可放在 `raw/` 中；巴黎图库同理。每套图库优先选择含对应标注和 JPG 图片的 `raw/` 布局，其次选择同级布局。图片和标注须成套放置，`cache/`、`results/` 仍与脚本同级。

| 位置 | 用途 |
| --- | --- |
| `roxford5k/gnd_roxford5k.pkl` 或 `raw/roxford5k/gnd_roxford5k.pkl` | 官方标注、查询框与图片顺序 |
| `roxford5k/jpg/` 或 `raw/roxford5k/jpg/` | 查询图和图库原图，可含子目录 |
| cache/roxford5k_dinos14_518_cls_full.npz | 归一化图库向量、裁剪后的查询向量、图库索引和配置 |
| results/roxford5k_dinos14_518_cls_full.json | 官方评测产生的 Medium、Hard 指标 |

使用巴黎图库时，将表中路径里的 `roxford5k` 换成 `rparis6k`。两套图库的缓存和评测结果均已随附，备齐所选图库的原图和标注即可启动。以下命令仅在对应文件缺失、需要重新生成时使用。缺少评测 JSON 时，在项目根目录运行 `.\.venv\Scripts\python.exe baseline.py score --dataset roxford5k --side 518 --pooling cls` 即可复用缓存评分。缺完整缓存时，将同一命令中的 `score` 改为 `full`。小样本缓存只用于检查流程，页面不显示正式 mAP。

## 界面截图

ROxford5k 完整图库，DINOv2 ViT-S/14、224 px、CLS，查询 Q13。截图使用 CPU 验证环境的实测时间；在本机切换至 518 px 配置即可查看课堂实验对应的结果。

![官方裁剪查询、图库指标与 Top-10 检索结果](retrieval.webp)

### 上传图片示例

在 ROxford5k 完整图库（4,993 张）中，用 DINOv2 ViT-S/14（518 px，CLS）检索 `all_souls_000063.jpg`。第一名是图库中的同一张照片，余弦相似度为 1.0000。

![上传建筑照片后返回的 Top-10 检索结果](retrieval-upload.webp)

本次上传从服务端处理查询到产生排名耗时 81.1 ms，其中相似度计算和排序耗时 0.72 ms。左下角的 mAP 和 mP@10 来自 70 个官方查询的离线评测。
