# 1. 加载BPE分词器（比如HuggingFace的tokenizer）
from transformers import AutoTokenizer
# 使用 gpt2 作为示例，因为它使用 byte-level BPE，可以处理任意 utf-8 文本
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 2. 原始文本转令牌（返回token_id，数字形式，方便计算）
def text_to_bpe_tokens(text):
    # return_tensors='pt'返回张量，.numpy()转数组，squeeze()去掉多余维度
    tokens = tokenizer.encode(text, return_tensors='pt').numpy().squeeze()
    return tokens

# 3. 处理你的3个示例
example1_text = "今天天气很好，我想去公园散步，公园里有很多花，有玫瑰、月季、百合……（40多词），我很喜欢春天。"
example2_text = "昨天我去了超市，买了水果和零食，今天天气很好，我想去公园散步，公园里有很多花，有玫瑰、月季、百合……（50词重复），晚上我要回家做饭。"
example3_text = "今天天气很好，我想去公园散步，公园里有很多花，有玫瑰、月季、百合……（50词重复），周末打算约朋友一起去。"

# 转成令牌序列（数字数组）
tokens1 = text_to_bpe_tokens(example1_text)  # 长度≈53（50个重复S + 3个收尾令牌）
tokens2 = text_to_bpe_tokens(example2_text)  # 长度≈22+50+6=78（22个开头+50个S+6个结尾）
tokens3 = text_to_bpe_tokens(example3_text)  # 长度≈50+8=58（50个S+8个结尾）

print("example1", example1_text, "tokens1:", tokens1)
print("example2", example2_text, "tokens2:", tokens2)
print("example3", example3_text, "tokens3:", tokens3)


# 定义分隔符token_id（需确保不在BPE词汇表中）
SEP_TOKEN = 100

# 拼接全局序列
global_tokens = []
# 存储每个示例在全局序列中的起止位置（后续拆分用）
example_boundaries = []  # 格式：[(start1, end1), (start2, end2), (start3, end3)]

# 处理示例1
start1 = len(global_tokens)
global_tokens.extend(tokens1)
end1 = len(global_tokens)
example_boundaries.append((start1, end1))
global_tokens.append(SEP_TOKEN)  # 加分隔符

# 处理示例2
start2 = len(global_tokens)
global_tokens.extend(tokens2)
end2 = len(global_tokens)
example_boundaries.append((start2, end2))
global_tokens.append(SEP_TOKEN)

# 处理示例3
start3 = len(global_tokens)
global_tokens.extend(tokens3)
end3 = len(global_tokens)
example_boundaries.append((start3, end3))

# 最终global_tokens是包含所有示例+分隔符的大序列
print("global_tokens:", global_tokens)
print("example_boundaries:", example_boundaries)
