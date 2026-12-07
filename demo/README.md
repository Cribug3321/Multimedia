# 地标图像检索 Demo

在现有多媒体实验项目中运行。将 retrieval_demo.py、dino_encoder.py 放到 baseline.py 所在目录，保留 demo/ 子目录。使用项目原有的 Python 虚拟环境、原图、官方标注和 DINOv2 缓存。

课堂项目环境为 Windows、Python 3.12、PyTorch 2.8、i5-12400、RTX 5060 Ti（16 GB）、32 GB 内存。只运行官方查询时，特征检索在 CPU 上完成。

## Windows PowerShell 启动

在项目根目录双击 `start_demo.cmd` 即可启动；首次会将 Streamlit 1.50 安装到原项目的 .venv 中。如果习惯使用 PowerShell，也可以在同一目录逐行运行。

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\demo\requirements.txt
.\.venv\Scripts\python.exe -m streamlit run .\retrieval_demo.py --server.address 127.0.0.1
```

在浏览器中打开终端打印的本机地址，通常是 http://127.0.0.1:8501 。按 Ctrl+C 结束服务。再次使用只需执行第二行。选择官方查询可直接读取已缓存的特征。上传图片需要本机已缓存或可下载与图库相同版本的 facebook/dinov2-small 权重，支持 CUDA 和 CPU。

## 操作

1. 在“图库与特征配置”中选择完整图库。页面默认优先选用已有的 ROxford5k、518 px、CLS 完整缓存，支持 RParis6k 和原项目的 GeM 配置。
2. 选择“官方查询图”，可输入 Q13、Q40 或 Q64，调出与 E3 分析相同编号的建筑。页面显示官方标注框裁剪后的查询图、原始排名前十的图片、图库文件名和余弦相似度。
3. 在 Medium 和 Hard 之间切换。Medium 将 easy 和 hard 计为相关；Hard 只将 hard 计为相关，并将 easy 划入忽略项。原始排名和分数保持一致。
4. 选择“上传图片”，上传一张 JPG、PNG 或 WebP 建筑图，可预先裁剪到想找的地标。程序按当前配置实时提取查询特征，在同一图库中重新检索。
5. 左侧 mAP、mP@10 取自相同配置的官方评测 JSON，表示整套查询的离线成绩。右侧响应时间按本次查询实测。官方查询直接读取查询向量，上传查询包含图像解码和模型推理，首次上传还包含模型加载。缩略图生成、浏览器排版和传输不计入响应时间。

## 已有结果如何接入

以默认 ROxford5k、518 px、CLS 为例，项目应有以下输入。

| 位置 | 用途 |
| --- | --- |
| raw/roxford5k/gnd_roxford5k.pkl | 官方标注、查询框与图片顺序 |
| raw/roxford5k/jpg/ | 查询图和图库原图，可含子目录 |
| cache/roxford5k_dinos14_518_cls_full.npz | 归一化图库向量、裁剪后的查询向量、图库索引和配置 |
| results/roxford5k_dinos14_518_cls_full.json | 官方评测产生的 Medium、Hard 指标 |

已有完整缓存与结果时可以直接启动。缺少评测 JSON 时，仅运行 `python baseline.py score --dataset roxford5k --side 518 --pooling cls` 即可复用缓存评分。缺完整缓存时，将同一命令中的 `score` 改为 `full`。小样本缓存只用于检查流程，页面不显示正式 mAP。

## 界面截图

ROxford5k 完整图库，DINOv2 ViT-S/14、224 px、CLS，查询 Q13。截图使用 CPU 验证环境的实测时间；在本机切换至 518 px 配置即可查看课堂实验对应的结果。

![官方裁剪查询、图库指标与 Top-10 检索结果](retrieval.webp)

提交作业时，可在项目根目录原有的 README.md 中加入下面两行，直接引用已附的页面截图和运行说明。

```markdown
[检索 Demo 运行说明](demo/README.md)
![地标检索 Demo](demo/retrieval.webp)
```
