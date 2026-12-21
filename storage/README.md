# 数据盘迁移（第一批：顶层压缩包）

2026-12-22。工具为 storage/archive_copy.py，只用标准库。它只复制，不删除、不覆盖、不格式化。

## 盘点（只读）

- F:：exFAT，2.10 TB，几乎全空，没有卷标。E: 剩余 39 GB。
- 第一批共 14 个文件，234.90 GB：
  - E:\nuplan 顶层 3 个 train 压缩包：boston、pittsburgh、singapore，共 103.74 GB。
  - E:\nuscene 顶层 11 个文件，共 131.16 GB：
    - trainval01–07、09、10 的 blobs_lidar.tgz 共 9 个。part 08 不在这里，它的 keyframes 在 Downloads。
    - nuplan-maps-v1.0.zip。
    - nuplan-v1.1_mini.zip。
- 目标位置：F:\ego_data\nuplan\ 和 F:\ego_data\nuscene\，保留原文件名。
- 本批不动：
  - E:\nuplan\data（66 GB）和 E:\nuplan\maps（1.4 GB）。
  - Downloads 里的 keyframes 和 meta。
  - 仓库、artifacts、E 盘上的 Python 和其他程序。
- 原件全部保留。Round 9 的清点审计（tools/round9_inventory.py --audit E:/nuplan）会读取 E:\nuplan 的三个 train 压缩包，所以它们本来就必须留在原处。

## 安全规则

- 源文件只读打开。目标先写成 NAME.part。复制完成后复查大小、源文件的大小和修改时间，确认无误才改名为正式文件名。
- 读源文件的同时计算 SHA-256。verify 会把目标文件整个重读一遍再比对。
- 目标位置已有同名文件、但清单里没有对应记录时，整个运行停止，不覆盖。
- 剩余空间小于“待复制量 + 20 GB”时，开始前就停止。
- 日志写在本地 C: 盘：仓库下的 artifacts/storage/manifest.jsonl（不入库），不再写在被检查的 F: 上。manifest.csv 是汇总表，本地和 F: 各写一份。清单里的时间是 UTC。
- verify 不信任任何旧记录：同时重读 E: 上的源文件和 F: 上的副本，各算一次 SHA-256 再比对。F: 上旧日志里残存的哈希只用来交叉核对，只读不写。
- 中断后直接重跑 copy：已完成的文件会跳过，未完成的 .part 重新复制。

## 2026-12-22 第一次复制的情况

- 14 个文件全部复制完成，大小与源文件一致，共用约 7 小时（写入速度 9–13 MB/s）。
- 结束时整理汇总表失败：F:\ego_data\manifest.jsonl 有两段变成了全零，位置是 [0, 950) 和 [4096, 4270)。这两段对应 maps、mini、trainval01 三条记录，以及 pittsburgh 记录的后半段。
- 这些记录每条写完都调用过 fsync，说明这块盘或 USB 连接丢掉过已经确认写入的数据。大文件可能同样受影响，所以必须做两边独立重算的 verify，结论以 verify 为准。
- 9–13 MB/s 对 2 TB 移动硬盘明显偏慢，常见原因是接在 USB 2.0 口或集线器上，或者设备本身是闪存盘。
- 原清单里有 10 个完整哈希保留了下来，verify 会拿它们交叉核对。

## exFAT 还是 NTFS

exFAT 可以存放超过 4 GB 的文件，这一批用 exFAT 没有问题。但 exFAT 没有日志：写入过程中直接拔盘，可能连带损坏其他文件，所以每次都要先“安全删除硬件”再拔。如果这块盘只在 Windows 上用，NTFS 对断电和误拔更稳。F: 现在是空的，重新格式化代价很小，但是否格式化由用户决定，工具不会做。如果决定改用 NTFS，必须在复制之前，由用户自己执行（会清空 F:）：

```
format F: /FS:NTFS /Q /V:EGO_DATA
```

保留 exFAT 也可以，只加一个卷标：`label F: EGO_DATA`。

## 步骤（在仓库根目录，CMD）

```
"%EGO_PY%" storage\archive_copy.py plan
"%EGO_PY%" storage\archive_copy.py copy
"%EGO_PY%" storage\archive_copy.py verify
"%EGO_PY%" storage\archive_copy.py probe
```

- verify 最好在安全删除并重新插上 F: 之后再运行，这样读到的是磁盘上的数据，而不是内存缓存。它会同时读 E: 和 F:，每个文件分别显示两边的读取速度。
- copy 会实时显示速度。234.9 GB 在 100、150、200 MB/s 下大约分别需要 39、26、20 分钟，verify 再花差不多同样的时间。

## 之后（另行确认）

1. 让依赖原路径的脚本可以配置，然后从 F: 实际试读：
   - v5/prepare.py：--archive 参数的默认值写死为 E:/nuscene/v1.0-trainval01_blobs_lidar.tgz。
   - v5/prepare52.py：路径直接写死。
   - v4/viewer.py、v5/prepare54/56/57、v5/reference57：读取 Downloads 里的 trainval08_keyframes 和 trainval_meta。
2. 清理原件前，必须由用户再次确认。E:\nuplan 的三个 train 压缩包还要满足 Round 9 审计，在 Round 9 结束前不删。
