# 训练数据去重提升语言模型性能

本仓库包含用于去重语言模型数据集的代码，如 Katherine Lee, Daphne Ippolito, Andrew Nystrom, Chiyuan Zhang, Douglas Eck, Chris Callison-Burch 和 Nicholas Carlini 所著论文 ["Deduplicating Training Data Makes Language Models Better"](https://arxiv.org/abs/2107.06499) 中所述。
我们发布了 ExactSubstr 去重实现（使用 Rust 编写）以及我们在论文中用于执行 ExactSubstr 去重和检查结果的脚本（使用 Python 编写）。
我们还发布了对 C4、RealNews、LM1B 和 Wiki-4B-en 运行 NearDup 去重后得到的文档聚类结果。

这不是 Google 的官方支持产品。

## 为什么要通过去重？

当数据集通过从互联网抓取原始文本创建时，这通常会导致相同的序列被重复多次（例如，我们在 C4 数据集中发现一个 50 个单词的序列重复了 60,000 次）。
在去重后的数据集上训练模型速度更快（因为它们看到的总样本更少），并且实验结果表明，其困惑度（perplexity）与在未去重数据上训练的模型相似或更好。此外，当训练数据经过良好去重后，语言模型不太可能表现出记忆化（memorization）现象。

## 引用这项工作

如果您使用此仓库或我们的去重数据集，您可以引用：

```
@inproceedings{lee2021deduplicating,
      title={Deduplicating Training Data Makes Language Models Better}, 
      author={Katherine Lee and Daphne Ippolito and Andrew Nystrom and Chiyuan Zhang and Douglas Eck and Chris Callison-Burch and Nicholas Carlini},
    booktitle = "Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics",
    year = "2022",
    publisher = "Association for Computational Linguistics"
}
```

# 精确去重代码

我们提供了论文中使用的精确去重技术的实现。
这在很大程度上是研究代码：它对于我们设计的目的（去重文本数据集）很有效，但它可能无法直接满足您的需求。
为了发布 1.0.0 版本，我们进行了相当大的清理（请参阅下面的发布历史）。
如果您想去重小型（<10GB）数据集，它应该可以在任何具有约 16GB RAM 和几个 CPU 核心的现代机器上运行。一如既往，机器越大越好。
如果您想去重像 C4（~300GB）这样大小的数据集，您将需要一台拥有尽可能多核心（我们使用了 96 个核心）和 >600GB RAM 的机器。您还需要 >1TB 的硬盘空间。如果您的机器足够大，它可以处理的数据集大小应该没有上限（好吧，2^64-1 字节是限制，但我认为我们都同意这基本上是无限的）。

我们在 [src/table.rs](src/table.rs) 中构建了一个后缀数组（基于 [Andrew Gallant 的后缀数组实现](https://github.com/BurntSushi/suffix/)）。它与原始版本有一些小的更改，使我们不能直接将此库作为 crate 导入。首先，我们需要 64 位整数。原始实现说 u32 适用于“合理大小的文档（~4GB）”，但我们处理的是不合理大小的文档。所以我们需要 u64。其次，我们要的不是 UTF8 字符串。一切都是 [u8] 字节数组，因为我们可能在处理无效 UTF8 的 token 序列。
[src/main.rs](src/main.rs) 其余部分的主要复杂性在于我们要并行运行，而且我们可能无法将整个后缀数组放入内存。因此，我们所有的算法都是围绕这些约束设计的。


## 安装

要运行 Rust 去重器，您需要安装 Rust：

```curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh```

您还需要一个 C 编译器，如果您还没有，`sudo apt-get install gcc` 可以解决这个问题。

如果您还想生成要运行 rust 脚本的数据集（您可能需要，至少为了跟随这个演示），那么您将需要 python 依赖项：

```
pip3 install numpy scipy sentencepiece
pip3 install -r requirements-tf.txt
```


## 基本用法

本节将介绍如何开始使用代码。
稍后我们将介绍如何实际去重数据集，现在我们将只介绍它是如何工作的基本知识。

首先运行

```cargo build```

来编译 rust 代码，然后运行

```python3 scripts/load_dataset.py --data_dir $LOAD_DIR --save_dir $SAVE_DIR --name $DATASET --split $SPLIT [--tokenize]```

例如，要获取 Wiki40B 测试集（您应该这样做，以跟随演示），请运行

```python3 scripts/load_dataset.py --data_dir ~/tensorflow_datasets --save_dir data --name wiki40b --split test```

这在测试集上运行应该只需要一分钟左右。

如果数据集非常大，您可能想要添加 `--tokenize` 标志。这将通过使用 GPT-2 分词器对其进行分词，从而将数据集缩小大约两倍。

这将创建一个名为 `data/wiki40b.test` 和 `data/wiki40b.test.size` 的文件。
第一个文件包含整个 Wiki40B 测试集的内容，第二个文件包含每个单独训练示例开始的字节偏移量（按排序顺序）。

从这里我们现在可以构建这个现在在单个文件中的整个数据集的后缀数组。

```python3 scripts/make_suffix_array.py [path/to/dataset]```

例如，如果您运行（您应该这样做以跟上！）
```python3 scripts/make_suffix_array.py data/wiki40b.test```

这将创建一个包含后缀数组的文件 `data/wiki40b.test.table.bin`。同样，这应该很快。测试集应该在大约一分钟内处理完毕。

（在较大的文件上运行时，如果您收到打开文件过多的错误，那是因为此脚本打开了大量文件。您应该运行 `ulimit -Sn 1000000` 来“修复”该错误。您可能希望在作业运行十小时后崩溃之前预先执行此操作。）

### 查询后缀数组以查找重复示例

我们还不会去重数据集。
首先，让我们看看如何计算特定示例重复的频率。
为此，请运行

```python3 scripts/count_occurrences.py --suffix [path/to/dataset] [--query query_string] [--query_file /path/to/query]```

这应该非常快。即使您在数百 GB 的数据集上运行，它也应该只需要几秒钟，其中大部分时间主要用于 Python 启动。实际的核心查找只需要 O(log(dataset_size)) 时间，通常在毫秒级。

在 LM1B 测试集上，运行 `python3 scripts/count_occurrences.py --suffix data/wiki40b.test --query " on Tuesday"` 应该返回 289。如果您对数据集进行了分词，那么您也应该将 `--tokenize` 传递给 `count_occurrences.py`，以获得相同的结果（加上或减去分词差异）。

如果您想确认输出的数字是正确的（假设您没有分词），您可以运行 `cat data/wiki40b.test | grep -ao " on Tuesday" | wc -l` 并获得相同的结果（更慢）。

## 去重数据集

现在让我们解释如何像我们在论文中所做的那样去重数据集。作为一个运行示例，我们将继续使用 LM1b 测试集。


### 查找文档中的所有重复子字符串

去重数据集的第一步是识别重复次数超过某个阈值的所有给定长度的子字符串。为此，我们运行 `self-similar` 命令：

```
cargo run self-similar --data-file data/wiki40b.test --length-threshold 100 --cache-dir /tmp/cache --num-threads 8
```

对于较大的数据集，您可能希望将 num-threads 替换为您机器上的核心数。它完全并行化，所以没有理由不这样做。不过现在，为了使本指南保持正常，请将其保持在 8。

输出应该是字符串

```
Duplicates found: 3374227
```

这意味着去重器发现了 3,374,227 个长度为 100 的序列存在于数据集的其他地方。这里的长度阈值完全取决于数据集。在我们的论文中，我们使用了 50 个 token（即 100 字节——所以请记住，如果您传递 --tokenize，您需要将长度阈值的字节数加倍）。

此时，去重器会将一堆文件转储到缓存目录。这里有两种文件
- /cache/dups_$DATASET_A-B
- /cache/sizes_$DATASET_A-B

每个 `dups` 文件都是指向数据集中对应于重复多次的序列的指针列表。每个文件都有对应于后缀数组中项目 A 到 B 的重复项。所有这些文件加起来应该总共有 28,464 个条目。重复项都聚集在一起，因此同一字符串的所有重复项应该按顺序出现。

每个 `sizes` 文件说明了簇的大小。这通常是一个小数字。

所有指针的大小相同，但指针的大小取决于数据集的大小。我们使用可以寻址整个数据集的最小指针大小。对于 LM1B 测试集，这是一个 32 位指针。对于训练集，它将是一个 40 位指针。对于更大的文档，它可能是 48 位。这有助于节省磁盘内存。

上面的解释可能令人困惑。让我们看一个例子。让我们找到数据集中的第一个重复项：
```
$ xxd /tmp/cache/sizes_wiki40b.test_0-64596445 | head -n 1 
00000000: 0200 0000 0200 0000 0200 0000 0200 0000  ................
$ xxd /tmp/cache/dups_wiki40b.test_0-64596445 | head -n 1 
00000000: daa4 ae05 8c7a 8505 c7a4 ae05 797a 8505  .....z......yz
```

回想一下这些指针是 32 位指针。您可以通过检查 /tmp/data/lm1b.test 和 /tmp/data/lm1b.test.table.bin 之间的大小比率来确定这一点。
所以这表示第一个重复簇的大小为 2，从数据文件中的位置 0x05aea4da 开始，
第二个出现在位置 0x05857a8c。要确认这一点，您可以运行
```
$ python3
>>> open("data/wiki40b.test","rb").read()[0x05aea4da:0x05aea4da+100]
b'\n        \n          t\n          \n            0\n          \n        \n        ,\n        \n          t\n  '
>>> open("data/wiki40b.test","rb").read()[0x05857a8c:0x05857a8c+100]
b'\n        \n          t\n          \n            0\n          \n        \n        ,\n        \n          t\n  '
```

我们已经确认此示例在数据集中被正确识别了两次。
这是一个相当无聊和良性的重复项，但它绝对是正确的。
（给读者的练习：您如何计算此字符串在数据集中重复的次数？应该是两次。您可以检查一下吗？）


### 收集重复项

下一步是将我们找到的所有长度为 100 的序列收集在一起，以找出我们应该从数据集中删除的内容。
为了理解为什么这是必要的，想象一下我们有一个长度为 200 的序列重复了不止一次。
我们当前的数据会将此序列标记为重复 99 次——每次初始字节出现匹配时一次。

此步骤将其简化为仅查找重复多次的字节范围 [a,b)。
为此，请运行
```
cargo run collect --data-file data/wiki40b.test --cache-dir /tmp/cache --length-threshold 100 > /tmp/wiki40b.test.remove.byterange
```

这里的输出将是一长串字节对范围
```
...
out
41887 41999
42347 42479
42507 42715
42741 42931
43101 43315
43891 43993
44021 44220
44366 44604
...
```

这意味着数据集中从字节 41887 到字节 41999 的子字符串重复了不止一次，应该被删除，从字节 42347 到 42479 的数据也是如此，依此类推。
让我们检查一下。
```
$ python3
>>> data=open("data/wiki40b.test","rb").read()
>>> data[41887:41999]
b'8\xc2\xa0km\xc2\xb2), all of it land.\n_START_SECTION_\n2010 census\n_START_PARAGRAPH_\nAs of the census of 2010, there were 2,5'
>>> data.count(data[41887:41999])
1 ## WHAT??? See below
>>> data[42347:42479]
b'% from other races, and 0.9% from two or more races. Hispanic or Latino of any race were 2.5% of the population._NEWLINE_There were '
>>> data.count(data[42347:42479])
2
```

好的，这里发生了什么？第一个看起来只重复了一次（但第二个看起来正确）。
好吧，如果您实际检查一下，我们会说的是：包含在范围 41887 到 41999 中的每个字节都是至少一个长度为 100 的重复匹配的成员。
所以虽然整个序列没有重复，但子序列重复了。例如：

```
>>> data.count(data[41887:41887+100])
9
>>> data.count(data[41999-100:41999])
2
```

在我们的论文中，我们建议只获取所有这些已识别的重复序列，并将它们从数据集中完全删除。
这在某种程度上破坏了文本流，例如，如果之前有一个例子“Alice wanted to go to the store”，我们在 10 个字符的级别上去重，我们可能会完全删除“ to go to the ”，剩下的就是“Alice wantedstore”。
实际上，我们发现这并没有破坏语言模型，因为我们删除的文本相对较少，所以这些中断不会造成伤害。

您究竟如何写出已去重的数据集取决于数据集开始时的格式。
如果您只是在 wiki40b 上运行此操作，我们提供了一个脚本来为您执行此转换，该脚本将输出另一个有效的 TensorFlow Dataset 目录。但是，如果您使用其他数据集，这部分您必须接手并编写其余部分。

要运行 wiki40b 脚本，您可以直接运行此命令

```
python3 scripts/finish_dedup_wiki40b.py --data_dir ~/tensorflow_datasets/ --save_dir /tmp/tfds_wiki40b --name wiki40b --split test --suffixarray_dir data --remove /tmp/wiki40b.test.remove.byterange
```

这将创建一个名为 `/tmp/tfds_wiki40b_dedup` 的新目录，并且需要几分钟才能完全处理。

然后，您可以通过使用生成的输出重新运行管道来验证去重是否成功。去重阶段发现的不是 3,374,227 个重复序列，而应该是 374 个。重要的是，您可以检查这 374 个重复项不是管道的错误：它们是现在重复的新序列，而以前没有重复。您可以通过在原始数据集中运行 `count-occurrences` 来检查这些（现在）出现两次的序列。

为此，只需自上而下重新运行所有内容：
```
python3 scripts/load_dataset.py --data_dir /tmp/tfds_wiki40b_dedup --save_dir data_dedup --name wiki40b --split test
python3 scripts/make_suffix_array.py data_dedup/wiki40b.test
cargo run self-similar --data-file data/wiki40b.test --length-threshold 100 --cache-dir /tmp/cache --num-threads 8
```

并观察输出

```
Duplicates found: 374
```

为什么我们会得到新的重复项？考虑下面的例子，我们将删除所有重复两次的 4 个字符的序列：`e a b c d f g h . e f a b c d g h`。最初序列 `a b c d` 重复两次。所以我们把它们都删除了，现在剩下的文件是 `e f g h . e f g h`。这个文件仍然有重复项！并不是第一次运行失败了，而是在进行第一次去重时，我们最终得到了更多（新的）重复项。

为了生成我们论文的结果，我们运行了两次去重器。这通常会将重复项的数量减少 100,000 倍以上，这实际上意味着对于普通数据集几乎为零，或者对于大规模 100GB+ 数据集只有几百个。



## 完整的端到端数据集去重示例

好的，也许您不喜欢阅读。您跳过了上面的整个部分。（老实说，我不怪您。）您只是想让它运行。
那就照做

```
bash scripts/run_pipeline.sh
python3 scripts/finish_dedup_wiki40b.py --data_dir ~/tensorflow_datasets/ --save_dir /tmp/dedup --name wiki40b --split test --suffixarray_dir data --remove /tmp/wiki40b.test.remove.byterange
```

这将自上而下运行整个去重管道，从加载 wiki40b 测试集开始，然后创建后缀数组，查找所有重复序列，将它们合并到序列范围，最后吐出一个去重的 TF Dataset，您可以像往常一样使用它。

请注意，这个完成脚本通常是管道中最慢的部分，尽管做的工作最少。我确信这是可以并行化或加快速度的东西，但这不仅是算法问题，更是工程问题。这并不是特别有趣。如果您想这样做并提交 PR，我们将很高兴接受。

## 完整的端到端单文件去重示例

如果您有一个大的单个文件，并想从该文件中删除所有长度为 N 的重复项，我们也在这里提供了辅助脚本

```
bash scripts/deduplicate_single_file.sh [path/to/source] [path/to/destination] [dup_length_threshold] [num_cores]
```



## 高级用法

上述脚本通过调用核心 Rust 后缀数组去重器来工作。如果您想自己执行每个步骤，可以使用以下选项：

### 单线程后缀数组构建

要为任何特定文件构建后缀数组，您可以运行

```cargo run make --data-file [file_path]```

这将创建一个名为 `[file_path].table.bin` 的文件，其中包含所提供文件的后缀数组。该算法是线性时间的，但 (a) 仅在单个核心上运行，并且 (b) 具有内存要求 `O(big * len(file))`，这对于大文件来说是令人望而却步的。

### 并行后缀数组构建

要构建极大文件（例如，RAM 与可用内存差不多）的后缀数组，最好运行脚本

```python scripts/make_suffix_array.py [file_path]```

此脚本将通过将单个文件拆分为块，为每个块生成后缀数组，然后将后缀数组合并在一起以形成完整的后缀数组来并行构建后缀数组。请注意，通常该算法是二次的，但是当最大子字符串长度相对于总文件长度较短时（就像为 N 个独立训练示例生成后缀数组时一样），它永远不会达到这种最坏情况的行为。

这两个步骤如下所述。

#### 从文件片段构建后缀数组片段

首先从文件片段生成后缀数组。这是通过运行来实现的

```cargo run make_part --data-file [file_path] --start_byte [byte_offset] --end_byte [byte_offset]```

并为给定文件的 [byte_start] 和 [byte_end] 之间的字节序列构建后缀数组。可以并行运行其中的多个以快速构建文件的后缀数组。

#### 合并后缀数组片段以创建单个后缀数组

鉴于几个独立的后缀数组，合并它们现在只需调用

```cargo run merge --suffix-path [path_to_partial_suffix_tree] [--suffix-path [another_path_to_partial] ...] -- output-file [tmp_output_directory] --num-threads [number-of-machine-cores]```

在输出目录中生成有序后缀数组片段的集合。最后一步只需要将这些合并在一起

```cat [tmp_output_directory]/* > [file_path].table.bin```

### 查找重复项

给定上一节生成的后缀数组文件，现在可以查询它以获取有趣的统计信息。
最简单的操作，计算特定子字符串的出现次数，需要 O(log(N)) 时间和 O(query_length) 内存要求，（如上所示 `scripts/count_occurrences.py`）。为此，您可以运行：

```cargo run count-occurrences --data-file /path/to/dataset --query-file /path/to/query_file```

（确实，python 脚本只是一个包装器，使调用它更好，并具有分词选项。）
这主要用作命令行界面，与数据集交互以查找有趣的属性。要运行更复杂的分析，请使用下面描述的工具：

#### 查找两个不同文档之间的重复项

给定文档 A 和另一个文档 B，我们可以通过以下方式找到两者之间的所有重复项：(1) 为两者构建后缀数组，然后 (2) 线性遍历后缀数组以查找给定长度的所有重复项。

一旦构建了数据集的后缀数组，该算法因此需要时间 O(len(dataset) + len(query)) 和空间 O(len(dataset))。当对数据集的查询数大于 O(len(dataset)/log(len(query))) 时，最好运行此算法。但是请注意，之前的代码需要 *磁盘寻道*，而此实现是后缀数组表的线性扫描，因此实际上这里至少有 10 倍的加速。作为一个粗略的数量级，对于具有 ~100GB 的数据集，当查询超过几兆字节的文本时，运行 `across-similar`（如下所述）会更快。否则运行 `count_occurances` 可能更快。

请注意，此命令还要求整个数据集适合内存。对于许多数据集来说这不是问题，但 C4 数据集是 350 GB，Pile 数据集是 750 GB（即使在分词之后）。因此，机器必须有大量 RAM 才能使其工作。

```cargo run across-similar --data-file-1 [dataset1] --data-file-2 [dataset2] --length-threshold [num_bytes] --cache-dir [where/to/save] --num-threads [N]```

这将创建文件（类似于 self-similar 命令，包含 dataset2 中也存在于 dataset1 中的所有示例的位置，同时也包含 dataset1 中也存在于 dataset2 中的所有示例的位置。如前所述，输出既有包含 `length-threshold` 重复项出现位置的字节偏移量的 `dups` 文件，也有给出每个簇大小的 `sizes` 文件。

再次可以运行

```cargo run collect --data-name [dataset1 or dataset2]```

这将向标准输出写入字节范围 [a,b)，其中此范围内的所有 token 都是包含在另一个文档中的重叠部分的一部分。

#### 查找一个文档内的重复项

要查找包含在一个文档内的重复项（例如，实际去重我们论文中所做的数据集），请运行命令

```cargo run self-similar --data-file [path] --length-threshold [bytes] --cache-dir [where/to/save] --num-threads [cpu cores]```

这将找到数据集中超过给定长度阈值的所有重复子字符串。
要查看它是如何使用的，请看上面它作为数据集去重过程的一部分被调用的地方。
再次运行 collect_similar 来查找重复示例的索引。

## Rust 去重器版本历史

版本 0.1.0 是再现论文的初始代码发布。
- 代码能工作，但相当糟糕。
- 如果您不得不看它，我很抱歉。
- 除非您明确尝试重现我们的论文，否则您不想看这段代码。

版本 1.0.0 是代码的完全重构。它不向后兼容。
- 后缀数组数据结构基本上是唯一保持不变的东西（感谢 Andrew Gallant，他实际上懂得如何编写代码）。如果您从 0.1 升级到 1.0，您不需要重新生成后缀数组表。
- rust 代码现在使用参数解析，而不是依赖传递参数的顺序。所以 CLI 接口已经改变。
- 添加了单行脚本来去重单个文件或 TFDS 数据集。
- 中间数据文件已更改。这应该无关紧要，除非您正在查看代码的内部。如果是这样，那么您 *将* 需要重新生成中间数据文件
- 代码并非完全不可读，并且有注释。


# 近似去重结果

以下 CSV 包含三列：文档 ID、指示此文档是否在去重期间被删除的布尔值以及集群 ID。
具有相同集群 ID 的文档被识别为近似重复。对于 C4 和 RealNews，文档 ID 是与文档关联的 url。对于 Wiki-40B，它是 `wikidata_id`。LM1B 即将推出。

**名称**|**链接**|**大小**
:-----:|:-----:|:-----:
C4|[链接](https://storage.googleapis.com/gresearch/data_deduplication/c4.tar.gz)|13GB
RealNews|[链接](https://storage.googleapis.com/gresearch/data_deduplication/realnews.tar.gz)|1.4GB
Wiki-40B|[链接](https://storage.googleapis.com/gresearch/data_deduplication/wiki40b.tar.gz)|26MB
