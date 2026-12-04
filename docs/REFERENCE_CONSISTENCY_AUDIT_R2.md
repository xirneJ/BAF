# Dev/Final FID Reference 一致性审查（R2）

状态：只读审查，不修改冻结 reference 定义，不混用两台服务器的 reference。

## 1. 审查对象

旧服务器（`xyds25@ubuntu`）：

```text
data/stats/bgc-dev-5k-inception-2015-12-05-stat-mean_cov.pkl
sha256 e49640ddc9c2fc74445f08889eeacc17c4f9464e1855c5e4298e23344f02bfe6

data/stats/bgc-final-30k-inception-2015-12-05-stat-mean_cov.pkl
sha256 f7e1f2a63344d26f4c490e834a96e33b8f9265d62122fc0164f5275a0f5bf301
```

新服务器（`sliu@test-desktop`）：

```text
data/stats/bgc-dev-5k-inception-2015-12-05-stat-mean_cov.pkl
sha256 0aa139bf0c34ed78206a3fe4476df2f6cd2a4495d87e66a074a990a1e0206ef7

data/stats/bgc-final-30k-inception-2015-12-05-stat-mean_cov.pkl
sha256 84c6f46965265d34f7bad9e818c0d7c0b23a8ffe7e8ccae3bb2ceb494ec31c71
```

## 2. 结论摘要

```text
split 文件：完全一致
Dev 5000 张图片：SHA 清单完全一致
Final 30000 张：29999 张一致，1 张不同
Inception 权重：SHA256 完全一致
关键 FID 源码文件：git blob hash 完全一致
Dev reference 数值差异：很小
同一组 0014 生成样本的 FID 差异：0.0023
```

判定：

```text
新旧 reference 不能混用
但 Dev reference 的差异对 FID 的影响远小于本阶段工程结论所需精度
Final 的 reference 受 1 张不同图片和环境差异影响，正式 Final 必须固定使用一套 reference
```

## 3. split 文件

旧/新 `p0_splits`：

```text
dev          9ed6e68425734cafe91bdd49ddbcf3c914da926a5d9962bd91eadd1aae48f3f3
final        858b99d4691bd04b6cf8110df314f25fefcbc61c09f8e2b59b9c5c60f574126b
meta_holdout 61e8e2ef4adeb1073a34c1b44836ae2ef4d2182ce8ac5c4744ca11291b7edbe7
meta_train   886ee99fff76aab08238fd513641be3b5ed652101066d9e7ff62017d68c96ed7
```

完全一致。

## 4. 实际图片文件

对 split 中每个文件名计算 SHA256，再对 `(filename, file_sha256)` 清单计算聚合 SHA256。

旧服务器：

```text
Dev:   5000 / 5000 文件，bytes 682909173
       manifest a136d2662561cbbf1b0c0c27fa0bef71d5403a4391cab9c3ef3cf8f90a43d34c
Final: 30000 / 30000 文件，bytes 4037039126
       manifest ba9c3b4dba675e998c1dfb75101556bb26b49fc477c34cafb53d1361d8dc8c8e
```

新服务器：

```text
Dev:   5000 / 5000 文件，bytes 682909173
       manifest a136d2662561cbbf1b0c0c27fa0bef71d5403a4391cab9c3ef3cf8f90a43d34c
Final: 30000 / 30000 文件，bytes 4037302709
       manifest a6eb2f3c202845e70c99f8df977bfc6216e97016121ef07888d95cc856a8f129
```

结论：

```text
Dev 图片字节级完全一致。
Final 有 1 张不同：
  ilsvrc2012_val_00019877.jpeg
  旧：244013 bytes，RGB，像素 SHA 5f2da7e9...
  新：507596 bytes，CMYK，像素 SHA 9d8c1c3e...
  两张图片尺寸相同 614x461，但不是同一编码/颜色空间。
```

影响：Final reference 不能视为旧/新严格同一数据；P1 使用 Dev，不受该单张差异影响。

## 5. Inception 权重

两台服务器实际使用的 detector 文件：

```text
~/.cache/dnnlib/downloads/
  a866f8d678872dcf6fcf60ddd09807ab_...inception-2015-12-05.pt

sha256 f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4
```

旧/新完全一致。

## 6. 代码与预处理实现

关键文件 git blob hash 旧/新一致：

```text
src/metrics/metric_utils.py
src/metrics/metrics.py
src/metrics/detectors.py
src/data/datasets.py
src/metrics/metric_main.py
```

旧服务器 HEAD `c457966`，新服务器 HEAD `bba2268`；上述 FID 路径文件未变化。
因此 detector、特征提取、参考统计和 FID 距离实现相同。

预处理代码相同：

```text
Image.open -> RGB -> center crop -> area resize -> uint8
```

## 7. mean / covariance 数值差异

使用 reference pkl 的 `raw_mean` 和 `raw_cov` 比较：

```text
Dev:
  num_items 5000 / 5000
  feature_shape (2048,) / (2048,)
  mean_abs_max      0.544493689
  mean_abs_mean     0.0630459843
  mean_rel_l2       6.94169945e-05
  cov_abs_max       0.674709124
  cov_abs_mean      0.0281178251
  cov_rel_l2        0.000110548643

Final:
  num_items 30000 / 30000
  feature_shape (2048,) / (2048,)
  mean_abs_max      2.91982127
  mean_abs_mean     0.462485216
  mean_rel_l2       8.12399784e-05
  cov_abs_max       5.28509974
  cov_abs_mean      0.189416632
  cov_rel_l2        0.000136099334
```

Dev 图片完全相同，因此 Dev 的数值差异只能来自运行环境/特征计算的浮点差异。
环境：

```text
旧：Python 3.12.3, torch 2.15.0+cu132, torchvision 0.29.2+cu132, Pillow 12.3.0, scipy 1.13.1
新：Python 3.10.12, torch 2.14.1+cu130, torchvision 0.29.2+cu132, Pillow 12.3.0, scipy 1.10.0
GPU：旧 RTX 5090，新 RTX 4090
```

## 8. FID 影响

使用完全相同的一组 0014 step5001 生成样本（`data/generate/dev-0014-5k-nfe1`）：

```text
新 Dev reference: fid5k_full = 263.48284426553346
旧 Dev reference: fid5k_full = 263.48518249783170
绝对差：0.002338
相对差：约 8.9e-6
```

结论：

```text
Dev reference 差异对 FID 的实际影响约为 0.002
远小于当前 263 量级的工程诊断差异
但不能据此把新旧 reference 互换或混合使用
```

## 9. 差异图片的 canonical 核查

差异文件：

```text
ILSVRC2012_val_00019877.JPEG
```

旧服务器：

```text
path: /mnt/win/data/imagenet/val/ILSVRC2012_val_00019877.JPEG
sha256: ac2d4ba96d9b7c5b9f28a5c116479e8288425ad240f02d8b2439a56102ab8c86
size: 244013 bytes
decode: RGB, 614x461
metadata: JFIF, EXIF, XMP, Photoshop
```

新服务器：

```text
path: data/imagenet_val/imagenet_val/n13133613/ILSVRC2012_val_00019877.JPEG
sha256: 75413aece0dc58bcd9d4b89f664ab04cee3ade28317d81aeace455029e0000ba
size: 507596 bytes
decode: CMYK, 614x461
metadata: JFIF, Adobe, Photoshop, EXIF, XMP
```

来源：

```text
旧：/mnt/win/data/imagenet/val 本地副本，来源归档未记录 SHA/来源列表
新：ModelScope 数据集 tany0699/imagenet_val 下载的 imagenet_val.zip
    zip size 6670622155 bytes
    zip sha256 cd913c0d92850ce361a1be96195ec637e4b466ef54e0306a974d3ba6ccdf1734
    val.csv 提供类别映射
```

证据判断：

```text
旧文件是 RGB，且带 Photoshop/EXIF/XMP，不能证明是原始 ImageNet 归档字节。
新文件是 CMYK，带 Adobe marker，保留原始 CMYK 颜色空间；
旧文件更可能是经过 RGB 转换/再编码的派生文件。
新 zip 有明确 ModelScope 数据集来源和 SHA256。
```

但仅凭文件元数据不能完成权威 canonical 判定。  
在没有官方 ILSVRC2012 val 归档或可信 checksum 前，建议：

```text
1. 不替换当前新服务器 Final reference；
2. 将新服务器 ModelScope 文件作为 new-server canonical 候选；
3. 由用户/研究负责人确认后，再决定是否以旧文件重新生成 Final reference；
4. 若确认旧文件 canonical，则必须重新生成 Final reference 并记录新的 SHA/hash；
5. 不混用旧/新 Final reference。
```

